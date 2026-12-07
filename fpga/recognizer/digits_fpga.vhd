-- Digit recognizer on the ALINX AX301: full preprocessing and network on the FPGA.
--
-- Two serial ports, 8N1:
--   PC (CP2102), 921 600 baud, input and output
--   XIAO (J1 pin 3), 2 000 000 baud, input only
--
-- Frames received:
--   A5, 74 input bytes, sum         the network classifies input i (bits 3i..3i+2
--                                   of the bit stream, byte 0 and bit 0 first);
--                                   sum = sum of the 74 bytes, modulo 256
--   A6                              the XIAO sees no digit
--   B5, 13 456 bytes                116 x 116 image by rows: regular
--                                   preprocessing (stage 3), answers the mask
--   B6, 13 456 bytes                image: full preprocessing and network (stages
--                                   4 and 5; in stage 5 the XIAO camera sends it)
--   C0 / C1 (PC only)               ignore / listen again to the XIAO
-- A frame from the PC ignores the XIAO's bytes until it ends; a byte from the
-- PC abandons a half-received XIAO frame (the XIAO sends images almost
-- nonstop; otherwise the PC could not even send C0). A XIAO frame only
-- starts after 2 ms without XIAO bytes. If more than 2 ms pass between the
-- bytes of a frame, it is dropped. An image that starts before the answer to
-- the previous one has finished is received and thrown away (no answer): the
-- mask and the values of the previous one remain in use.
--
-- Answers (always on the PC port, little endian):
--   5A, digit, margin (3), 10 scores (3 each, signed), sum of the middle 34
--   5B  answer to A6          EE  frame with an error
--   5C, t_used, t_new, contrast, CRC of s (4), CRC of f (4), ink pixels (2),
--       mask (1 682 bytes, bit 0 first, in reading order), sum of everything
--       between the header and the sum
--   5D, t_used, t_new, flags (bit 0 contrast of t_used, 1 empty, 2 overflow),
--       ink pixels (2), labels (2), remaining ink (2), y0, y1, x0, x1,
--       nh, nw, N (2), cx, cy, the 196 inputs (one byte each), and the same as
--       5A from the digit on (34 bytes), sum
--
-- The network inputs live in a memory of 3 banks of 256 values: A5 frames are
-- written alternating banks 0 and 1 (the network reads the other one, so a
-- frame arriving while it computes does not spoil it) and stage 4 writes bank 2.
--
-- Displays (right to left): digit seen ('-' if none), a blank and the margin
-- of the last image (up to 9999; blank if there was no digit or if the B6
-- image came out empty). LEDs: LED0 toggles with each network frame,
-- LED1 = last frame had an error, LED2 = a digit is seen, LED3 = heartbeat.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.net_types_pkg.all;

entity digits_fpga is
  generic (
    CLKS_PC   : natural := 54;                        -- 921 600 baud (less in simulation)
    CLKS_XIAO : natural := 25                         -- 2 000 000 baud
  );
  port (
    clk          : in  std_logic;                     -- 50 MHz
    rst_n        : in  std_logic;                     -- RESET button
    led          : out std_logic_vector(3 downto 0);
    seg_n        : out std_logic_vector(7 downto 0);
    sel_n        : out std_logic_vector(5 downto 0);
    uart_rx_pc   : in  std_logic;                     -- CP2102
    uart_tx_pc   : out std_logic;
    uart_rx_xiao : in  std_logic;                     -- J1 pin 3 (XIAO TX)
    buzzer_n     : out std_logic
  );
end entity;

architecture rtl of digits_fpga is
  constant MIN_MARGIN    : natural := 600;
  constant STABLE_FRAMES : natural := 3;
  constant INPUT_BYTES   : natural := 74;
  constant PIXELS        : natural := 116 * 116;
  constant MASK_BYTES    : natural := PIXELS / 8;   -- 1 682
  constant LEN_5D        : natural := 251;
  constant POS_INPUTS    : natural := 20;           -- position of the inputs in 5D
  constant POS_NET       : natural := POS_INPUTS + 196;
  constant MAX_GAP       : natural := 100_000;      -- 2 ms at 50 MHz
  constant DASH          : unsigned(3 downto 0) := x"A";
  constant BLANK         : unsigned(3 downto 0) := x"B";

  subtype byte_t is std_logic_vector(7 downto 0);
  type digits_t is array (0 to 5) of unsigned(3 downto 0);

  -- 7-segment pattern (g f e d c b a, 1 = on); A = dash, B = off.
  function seg7(v : unsigned(3 downto 0)) return std_logic_vector is
  begin
    case to_integer(v) is
      when 0      => return "0111111";
      when 1      => return "0000110";
      when 2      => return "1011011";
      when 3      => return "1001111";
      when 4      => return "1100110";
      when 5      => return "1101101";
      when 6      => return "1111101";
      when 7      => return "0000111";
      when 8      => return "1111111";
      when 9      => return "1101111";
      when 10     => return "1000000";
      when others => return "0000000";
    end case;
  end function;

  -- Byte i (0 = least significant) of a vector of at most 32 bits.
  function byte_of(v : std_logic_vector; i : natural) return byte_t is
    variable w : std_logic_vector(31 downto 0) := (others => '0');
    variable r : byte_t := (others => '0');
  begin
    w(v'length - 1 downto 0) := v;
    for k in 0 to 3 loop
      if i = k then
        r := w(8 * k + 7 downto 8 * k);
      end if;
    end loop;
    return r;
  end function;

  signal rst_sync : std_logic_vector(1 downto 0) := "00";
  signal rst      : std_logic;

  -- UART
  signal pc_data, xi_data : byte_t;
  signal pc_val, xi_val   : std_logic;
  signal tx_data  : byte_t := (others => '0');
  signal tx_send  : std_logic := '0';
  signal tx_busy  : std_logic;

  -- Frame reception
  type frame_t is (IDLE, INPUTS, CHECK, IMAGE);
  signal frame       : frame_t := IDLE;
  signal from_pc     : std_logic := '0';  -- the current frame comes from the PC
  signal ignore_xiao : std_logic := '0';
  signal n_bytes     : natural range 0 to PIXELS - 1 := 0;
  signal sum_rx      : unsigned(7 downto 0) := (others => '0');
  signal stage4      : std_logic := '0';  -- the current image is B6
  signal in_progress : std_logic := '0';  -- image received, its answer is pending
  signal discard     : std_logic := '0';  -- the current image is thrown away
  signal resp_done   : std_logic := '0';  -- the 5C or 5D answer has been sent
  signal gap_cnt     : natural range 0 to MAX_GAP := 0;
  signal xi_quiet    : natural range 0 to MAX_GAP := 0;  -- clocks without XIAO bytes
  signal no_digit    : std_logic := '0';
  signal frame_error : std_logic := '0';
  signal pp_new      : std_logic := '0';
  signal pp_pix      : byte_t := (others => '0');
  signal pp_val      : std_logic := '0';
  signal a5_bits     : std_logic_vector(9 downto 0) := (others => '0');  -- bits not yet split
  signal a5_n        : natural range 0 to 10 := 0;
  signal a5_i        : unsigned(7 downto 0) := (others => '0');
  signal led_frame   : std_logic := '0';
  signal led_error   : std_logic := '0';

  -- Network input memory (3 banks of 256 x 3 bits)
  type ram_x_t is array (0 to 1023) of unsigned(2 downto 0);
  signal ram_x     : ram_x_t;
  signal x_we      : std_logic := '0';
  signal x_wa      : unsigned(9 downto 0) := (others => '0');
  signal x_wd      : unsigned(2 downto 0) := (others => '0');
  signal x_ra      : unsigned(9 downto 0);
  signal x_q       : unsigned(2 downto 0);
  signal bank_a5   : std_logic := '0';
  signal bank_net  : unsigned(1 downto 0) := "00";
  signal from_n4   : std_logic := '0';   -- the network runs on the output of stage 4
  signal tx_x_addr : unsigned(7 downto 0) := (others => '0');

  -- Network
  signal net_start  : std_logic := '0';
  signal net_x_addr : unsigned(7 downto 0);
  signal net_busy   : std_logic;
  signal net_done   : std_logic;
  signal digit      : unsigned(3 downto 0);
  signal margin     : unsigned(ACC_WIDTH - 1 downto 0);
  signal s_val      : signed(ACC_WIDTH - 1 downto 0);

  -- Preprocessing
  signal pp_done      : std_logic;
  signal pp_t_used, pp_t_new : unsigned(7 downto 0);
  signal pp_contrast  : std_logic;
  signal pp_c_used    : std_logic;
  signal pp_crc_s, pp_crc_f : std_logic_vector(31 downto 0);
  signal pp_ink       : unsigned(13 downto 0);
  signal m_addr       : unsigned(13 downto 0);
  signal tx_m_addr    : unsigned(13 downto 0) := (others => '0');
  signal m_data       : std_logic;

  -- Stage 4
  signal n4_start     : std_logic := '0';
  signal n4_m_addr    : unsigned(13 downto 0);
  signal n4_m_we, n4_m_wd : std_logic;
  signal n4_m_wa      : unsigned(13 downto 0);
  signal n4_x_we      : std_logic;
  signal n4_x_addr    : unsigned(7 downto 0);
  signal n4_x_data    : unsigned(2 downto 0);
  signal n4_busy, n4_done, n4_empty, n4_ovf : std_logic;
  signal n4_labels    : unsigned(8 downto 0);
  signal n4_total     : unsigned(13 downto 0);
  signal n4_y0, n4_y1, n4_x0, n4_x1 : unsigned(6 downto 0);
  signal n4_nh, n4_nw : unsigned(4 downto 0);
  signal n4_n         : unsigned(8 downto 0);
  signal n4_cx        : unsigned(5 downto 0);
  signal n4_cy        : unsigned(4 downto 0);

  -- Digit seen
  signal candidate    : unsigned(3 downto 0) := DASH;
  signal repeats      : natural range 0 to STABLE_FRAMES := 0;
  signal seen         : unsigned(3 downto 0) := DASH;

  -- Margin in decimal
  signal bin          : unsigned(13 downto 0) := (others => '0');
  signal bcd          : unsigned(15 downto 0) := (others => '0');
  signal bcd_step     : natural range 0 to 14 := 14;
  signal margin_bcd   : unsigned(15 downto 0) := (others => '0');
  signal margin_blank : std_logic := '1';

  -- Answers
  type resp_t is (R_NONE, R_NET, R_NODIG, R_ERR, R_PP, R_N4);
  type sender_t is (FREE, PREPARE, MASK_READ, MASK_BIT, IN_READ, IN_DATA, LOAD, PAUSE, WAIT_TX);
  signal pend_net, pend_nodig, pend_err, pend_pp, pend_n4 : std_logic := '0';
  signal sender    : sender_t := FREE;
  signal resp      : resp_t := R_NONE;
  signal resp_i    : natural range 0 to 2047 := 0;
  signal resp_len  : natural range 1 to 2047 := 1;
  signal sum_tx    : unsigned(7 downto 0) := (others => '0');
  signal byte_tx   : byte_t := (others => '0');
  signal mbit      : natural range 0 to 8 := 0;
  signal ri        : natural range 0 to 63 := 0;  -- byte of the network part (as in 5A)
  signal rc        : natural range 0 to 9 := 0;   -- class of the score being sent
  signal rb        : natural range 0 to 2 := 0;   -- byte within the score

  -- Displays
  signal cnt_scan  : unsigned(14 downto 0) := (others => '0');
  signal pos       : natural range 0 to 5 := 0;
  signal shown     : digits_t;
  signal heartbeat : unsigned(24 downto 0) := (others => '0');
  signal led_seen  : std_logic;
begin
  buzzer_n <= '1';

  process (clk)
  begin
    if rising_edge(clk) then
      rst_sync  <= rst_sync(0) & rst_n;
      heartbeat <= heartbeat + 1;
    end if;
  end process;
  rst <= not rst_sync(1);

  u_rx_pc : entity work.uart_rx generic map (CLKS_BIT => CLKS_PC)
    port map (clk, uart_rx_pc, pc_data, pc_val);
  u_rx_xi : entity work.uart_rx generic map (CLKS_BIT => CLKS_XIAO)
    port map (clk, uart_rx_xiao, xi_data, xi_val);
  u_tx    : entity work.uart_tx generic map (CLKS_BIT => CLKS_PC)
    port map (clk, tx_data, tx_send, tx_busy, uart_tx_pc);

  u_net : entity work.digit_net
    port map (clk, net_start, net_x_addr, x_q, net_busy, net_done, digit, margin, rc, s_val);

  u_pp : entity work.preprocess
    port map (clk, pp_new, pp_pix, pp_val, pp_done, pp_t_used, pp_t_new, pp_contrast,
              pp_c_used, pp_crc_s, pp_crc_f, pp_ink, m_addr, m_data,
              n4_m_we, n4_m_wa, n4_m_wd);

  u_n4 : entity work.normalize
    port map (clk, n4_start, pp_new, pp_c_used, n4_m_addr, m_data, n4_m_we, n4_m_wa, n4_m_wd,
              n4_x_we, n4_x_addr, n4_x_data, n4_busy, n4_done, n4_empty, n4_ovf,
              n4_labels, n4_total, n4_y0, n4_y1, n4_x0, n4_x1, n4_nh, n4_nw, n4_n, n4_cx, n4_cy);

  m_addr <= n4_m_addr when n4_busy = '1' else tx_m_addr;

  ------------------------------------------------------ input memory
  x_ra <= bank_net & net_x_addr when net_busy = '1' else "10" & tx_x_addr;

  process (clk)
  begin
    if rising_edge(clk) then
      if x_we = '1' then
        ram_x(to_integer(x_wa)) <= x_wd;
      end if;
      x_q <= ram_x(to_integer(x_ra));
    end if;
  end process;

  --------------------------------------------------------- frame reception
  process (clk)
    variable got  : boolean;
    variable data : byte_t;
    variable pc   : std_logic;
    variable fr   : frame_t;
    variable busy : std_logic;
  begin
    if rising_edge(clk) then
      no_digit    <= '0';
      frame_error <= '0';
      pp_new      <= '0';
      pp_val      <= '0';
      x_we        <= '0';
      net_start   <= '0';
      n4_start    <= '0';

      -- When the preprocessing of a B6 image ends, stage 4 follows; when
      -- stage 4 ends, the network runs on bank 2.
      if pp_done = '1' and stage4 = '1' then
        n4_start <= '1';
      end if;
      if n4_done = '1' then
        bank_net  <= "10";
        from_n4   <= '1';
        net_start <= '1';
      end if;

      -- One byte per clock. The PC rules: its byte abandons a half-received
      -- XIAO frame (the XIAO sends images almost nonstop; otherwise the PC could
      -- not even send C0). XIAO bytes inside a PC frame are ignored.
      got  := false;
      fr   := frame;
      busy := in_progress;
      if pc_val = '1' then
        got := true; data := pc_data; pc := '1';
        if frame /= IDLE and from_pc = '0' then
          fr := IDLE;
          if frame = IMAGE and discard = '0' then  -- that image will get no answer
            busy := '0';
            in_progress <= '0';
          end if;
        end if;
      elsif xi_val = '1' and ignore_xiao = '0' and
            ((frame = IDLE and xi_quiet = MAX_GAP) or (frame /= IDLE and from_pc = '0')) then
        got := true; data := xi_data; pc := '0';
      end if;

      -- A XIAO frame only starts after 2 ms of silence on its line (it leaves
      -- 20 ms between images): if the FPGA started listening halfway through an
      -- image (C1, power-up, or the PC abandoned it), the remaining pixels are
      -- not taken for headers.
      if xi_val = '1' then
        xi_quiet <= 0;
      elsif xi_quiet < MAX_GAP then
        xi_quiet <= xi_quiet + 1;
      end if;

      -- Splits the bits of the A5 frame into 3-bit values (bit 0 first), one
      -- per clock between bytes. Stage 4 has priority when writing.
      if n4_x_we = '1' then
        x_we <= '1';
        x_wa <= "10" & n4_x_addr;
        x_wd <= n4_x_data;
      elsif a5_n >= 3 and a5_i < 196 and not got then
        x_we    <= '1';
        x_wa    <= '0' & bank_a5 & a5_i;
        x_wd    <= unsigned(a5_bits(2 downto 0));
        a5_bits <= "000" & a5_bits(9 downto 3);
        a5_n    <= a5_n - 3;
        a5_i    <= a5_i + 1;
      end if;

      if resp_done = '1' then
        in_progress <= '0';
      end if;

      if rst = '1' then
        frame       <= IDLE;
        ignore_xiao <= '0';
        in_progress <= '0';
      elsif got then
        gap_cnt <= 0;
        case fr is
          when IDLE =>
            frame   <= IDLE;  -- in case the PC abandoned a XIAO frame
            from_pc <= pc;
            if data = x"A5" then
              n_bytes <= 0;
              sum_rx  <= (others => '0');
              a5_n    <= 0;
              a5_i    <= (others => '0');
              frame   <= INPUTS;
            elsif data = x"A6" then
              no_digit <= '1';
            elsif data = x"B5" or data = x"B6" then
              n_bytes <= 0;
              frame   <= IMAGE;
              if busy = '1' then  -- the previous one has not finished: drop this one
                discard <= '1';
              else
                discard     <= '0';
                in_progress <= '1';
                pp_new      <= '1';
                if data = x"B6" then stage4 <= '1'; else stage4 <= '0'; end if;
              end if;
            elsif pc = '1' and data = x"C0" then
              ignore_xiao <= '1';
            elsif pc = '1' and data = x"C1" then
              ignore_xiao <= '0';
            end if;
          when INPUTS =>
            case a5_n is  -- appends the byte after the remaining bits
              when 0      => a5_bits <= "00" & data;
              when 1      => a5_bits <= '0' & data & a5_bits(0);
              when others => a5_bits <= data & a5_bits(1 downto 0);
            end case;
            a5_n   <= a5_n + 8;
            sum_rx <= sum_rx + unsigned(data);
            if n_bytes = INPUT_BYTES - 1 then
              frame <= CHECK;
            else
              n_bytes <= n_bytes + 1;
            end if;
          when CHECK =>
            frame <= IDLE;
            if unsigned(data) = sum_rx then
              bank_net  <= '0' & bank_a5;
              bank_a5   <= not bank_a5;
              from_n4   <= '0';
              net_start <= '1';
            else
              frame_error <= '1';
            end if;
          when IMAGE =>
            pp_pix <= data;
            pp_val <= not discard;
            if n_bytes = PIXELS - 1 then
              frame <= IDLE;
            else
              n_bytes <= n_bytes + 1;
            end if;
        end case;
      elsif frame /= IDLE then
        if gap_cnt = MAX_GAP then
          frame       <= IDLE;
          frame_error <= '1';
          if frame = IMAGE and discard = '0' then  -- cut short: there will be no answer
            in_progress <= '0';
          end if;
        else
          gap_cnt <= gap_cnt + 1;
        end if;
      end if;
    end if;
  end process;

  ------------------------------------------------------- digit seen and LEDs
  process (clk)
    variable now_d : unsigned(3 downto 0);
    variable r     : natural range 0 to STABLE_FRAMES;
    variable got   : boolean;
    variable t     : unsigned(15 downto 0);
  begin
    if rising_edge(clk) then
      -- Binary to decimal (double dabble), one bit per clock.
      if bcd_step < 14 then
        t := bcd;
        for d in 0 to 3 loop
          if t(4 * d + 3 downto 4 * d) >= 5 then
            t(4 * d + 3 downto 4 * d) := t(4 * d + 3 downto 4 * d) + 3;
          end if;
        end loop;
        t        := t(14 downto 0) & bin(13);
        bcd      <= t;
        bin      <= bin(12 downto 0) & '0';
        bcd_step <= bcd_step + 1;
        if bcd_step = 13 then
          margin_bcd <= t;
        end if;
      end if;

      got   := false;
      now_d := DASH;
      if net_done = '1' then
        got := true;
        -- An empty B6 image (no contrast or too many blobs) counts as
        -- "no digit", like the A6 frame.
        if margin >= MIN_MARGIN and not (from_n4 = '1' and n4_empty = '1') then
          now_d := digit;
        end if;
        if margin > 9999 then
          bin <= to_unsigned(9999, 14);
        else
          bin <= margin(13 downto 0);
        end if;
        bcd          <= (others => '0');
        bcd_step     <= 0;
        margin_blank <= from_n4 and n4_empty;
        led_frame    <= not led_frame;
        led_error    <= '0';
      elsif no_digit = '1' then
        got          := true;
        margin_blank <= '1';
        led_frame    <= not led_frame;
        led_error    <= '0';
      elsif frame_error = '1' then
        led_error <= '1';
      end if;

      if got then
        if now_d = candidate then
          if repeats < STABLE_FRAMES then
            r := repeats + 1;
          else
            r := repeats;
          end if;
        else
          r := 1;
        end if;
        candidate <= now_d;
        repeats   <= r;
        if r >= STABLE_FRAMES then
          seen <= now_d;
        end if;
      end if;

      if rst = '1' then
        candidate    <= DASH;
        repeats      <= 0;
        seen         <= DASH;
        margin_blank <= '1';
        led_error    <= '0';
      end if;
    end if;
  end process;

  ------------------------------------------------------------ answers
  process (clk)
    variable b : byte_t;
  begin
    if rising_edge(clk) then
      tx_send   <= '0';
      resp_done <= '0';
      if net_done = '1' then
        if from_n4 = '1' then pend_n4 <= '1'; else pend_net <= '1'; end if;
      end if;
      if no_digit = '1'    then pend_nodig <= '1'; end if;
      if frame_error = '1' then pend_err <= '1'; end if;
      if pp_done = '1' and stage4 = '0' then pend_pp <= '1'; end if;

      case sender is
        when FREE =>
          resp_i <= 0;
          ri     <= 0;
          rc     <= 0;
          rb     <= 0;
          sum_tx <= (others => '0');
          if pend_net = '1' then
            pend_net <= '0';   resp <= R_NET;   resp_len <= 36;  sender <= PREPARE;
          elsif pend_n4 = '1' then
            pend_n4 <= '0';    resp <= R_N4;    resp_len <= LEN_5D; sender <= PREPARE;
          elsif pend_pp = '1' then
            pend_pp <= '0';    resp <= R_PP;    resp_len <= 15 + MASK_BYTES; sender <= PREPARE;
          elsif pend_nodig = '1' then
            pend_nodig <= '0'; resp <= R_NODIG; resp_len <= 1;   sender <= PREPARE;
          elsif pend_err = '1' then
            pend_err <= '0';   resp <= R_ERR;   resp_len <= 1;   sender <= PREPARE;
          end if;

        when PREPARE =>  -- builds byte resp_i
          b := (others => '0');
          case resp is
            when R_NET | R_N4 =>  -- the network part: byte ri of the 5A answer
              if ri = 1 then
                b := std_logic_vector(resize(digit, 8));
              elsif ri >= 2 and ri <= 4 then
                b := byte_of(std_logic_vector(margin), ri - 2);
              elsif ri >= 5 and ri <= 34 then
                b := byte_of(std_logic_vector(s_val), rb);  -- class rc, byte rb
              end if;
              if resp = R_NET and resp_i = 0 then
                b := x"5A";
              elsif resp = R_N4 then
                case resp_i is
                  when 0  => b := x"5D";
                  when 1  => b := std_logic_vector(pp_t_used);
                  when 2  => b := std_logic_vector(pp_t_new);
                  when 3  => b := "00000" & n4_ovf & n4_empty & pp_c_used;
                  when 4  => b := std_logic_vector(pp_ink(7 downto 0));
                  when 5  => b := "00" & std_logic_vector(pp_ink(13 downto 8));
                  when 6  => b := std_logic_vector(n4_labels(7 downto 0));
                  when 7  => b := "0000000" & n4_labels(8);
                  when 8  => b := std_logic_vector(n4_total(7 downto 0));
                  when 9  => b := "00" & std_logic_vector(n4_total(13 downto 8));
                  when 10 => b := '0' & std_logic_vector(n4_y0);
                  when 11 => b := '0' & std_logic_vector(n4_y1);
                  when 12 => b := '0' & std_logic_vector(n4_x0);
                  when 13 => b := '0' & std_logic_vector(n4_x1);
                  when 14 => b := "000" & std_logic_vector(n4_nh);
                  when 15 => b := "000" & std_logic_vector(n4_nw);
                  when 16 => b := std_logic_vector(n4_n(7 downto 0));
                  when 17 => b := "0000000" & n4_n(8);
                  when 18 => b := "00" & std_logic_vector(n4_cx);
                  when 19 => b := "000" & std_logic_vector(n4_cy);
                  when others => null;
                end case;
              end if;
            when R_PP =>
              if resp_i = 0 then
                b := x"5C";
              elsif resp_i = 1 then
                b := std_logic_vector(pp_t_used);
              elsif resp_i = 2 then
                b := std_logic_vector(pp_t_new);
              elsif resp_i = 3 then
                b := "0000000" & pp_contrast;
              elsif resp_i <= 7 then
                b := byte_of(pp_crc_s, resp_i - 4);
              elsif resp_i <= 11 then
                b := byte_of(pp_crc_f, resp_i - 8);
              elsif resp_i <= 13 then
                b := byte_of(std_logic_vector(resize(pp_ink, 16)), resp_i - 12);
              end if;
            when R_NODIG => b := x"5B";
            when R_ERR   => b := x"EE";
            when R_NONE  => null;
          end case;
          byte_tx <= b;
          if resp = R_PP and resp_i >= 14 and resp_i < 14 + MASK_BYTES then
            tx_m_addr <= to_unsigned(8 * (resp_i - 14), 14);   -- 8 bits of the mask
            mbit      <= 0;
            sender    <= MASK_READ;
          elsif resp = R_N4 and resp_i >= POS_INPUTS and resp_i < POS_NET then
            tx_x_addr <= to_unsigned(resp_i - POS_INPUTS, 8);  -- one network input
            sender    <= IN_READ;
          else
            sender <= LOAD;
          end if;

        when MASK_READ =>  -- the memory takes one clock
          tx_m_addr <= tx_m_addr + 1;
          sender    <= MASK_BIT;

        when MASK_BIT =>
          byte_tx <= m_data & byte_tx(7 downto 1);
          if mbit = 7 then
            sender <= LOAD;
          else
            mbit      <= mbit + 1;
            tx_m_addr <= tx_m_addr + 1;
            sender    <= MASK_BIT;
          end if;

        when IN_READ =>  -- the input memory takes one clock
          sender <= IN_DATA;

        when IN_DATA =>
          byte_tx <= "00000" & std_logic_vector(x_q);
          sender  <= LOAD;

        when LOAD =>
          if resp_i = resp_len - 1 and resp_len > 1 then
            tx_data <= std_logic_vector(sum_tx);   -- last byte: the sum
          else
            tx_data <= byte_tx;
            if resp_i > 0 then
              sum_tx <= sum_tx + unsigned(byte_tx);
            end if;
          end if;
          tx_send <= '1';
          sender  <= PAUSE;

        when PAUSE =>  -- the transmitter takes one clock to raise "busy"
          sender <= WAIT_TX;

        when WAIT_TX =>
          if tx_busy = '0' then
            if resp_i = resp_len - 1 then
              sender <= FREE;
              if resp = R_N4 or resp = R_PP then
                resp_done <= '1';
              end if;
            else
              resp_i <= resp_i + 1;
              if resp = R_NET or resp_i >= POS_NET - 1 then
                ri <= ri + 1;
                if ri >= 5 then  -- moves to the next byte of the scores
                  if rb = 2 then
                    rb <= 0;
                    if rc < 9 then rc <= rc + 1; end if;
                  else
                    rb <= rb + 1;
                  end if;
                end if;
              end if;
              sender <= PREPARE;
            end if;
          end if;
      end case;
    end if;
  end process;

  ------------------------------------------------------------------ displays
  shown(0) <= seen;
  shown(1) <= BLANK;
  shown(2) <= BLANK when margin_blank = '1' else margin_bcd(3 downto 0);
  shown(3) <= BLANK when margin_blank = '1' else margin_bcd(7 downto 4);
  shown(4) <= BLANK when margin_blank = '1' else margin_bcd(11 downto 8);
  shown(5) <= BLANK when margin_blank = '1' else margin_bcd(15 downto 12);

  process (clk)
  begin
    if rising_edge(clk) then
      cnt_scan <= cnt_scan + 1;
      if cnt_scan = (cnt_scan'range => '1') then
        if pos = 5 then pos <= 0; else pos <= pos + 1; end if;
      end if;
      seg_n      <= not ('0' & seg7(shown(pos)));
      sel_n      <= (others => '1');
      sel_n(pos) <= '0';
    end if;
  end process;

  led_seen <= '0' when seen = DASH else '1';
  led      <= std_logic(heartbeat(24)) & led_seen & led_error & led_frame;
end architecture;
