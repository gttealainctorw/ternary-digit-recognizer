-- Regular preprocessing on the FPGA (stage 3).
--
-- Receives a WIDTH x HEIGHT image row by row and reproduces, with integers,
-- the first steps of preprocess.digit_ink (dark ink on paper):
--   v = 255 - pixel
--   s = smooth(v)           3 x 3 mean with replicated borders, rounded down
--   f = flatten(s)          s - local mean of radius R + 128, clipped to 0..255
--   t = otsu_threshold(hist f) and has_contrast(hist f, t)
--   mask = f > t_used
-- t_used is the Otsu threshold of the PREVIOUS frame (255 after a reset): each
-- pixel is thresholded as soon as it is computed, so f does not have to be kept.
--
-- Memory: a ring with the last 64 rows of v, the per-column sums of s, the
-- histogram and the 1-bit mask. Everything is computed with memory reads,
-- about 50 per pixel: about 8 000 clocks per row, far below the time a row
-- takes to arrive over the UART.
--
-- To check against Python it also returns the CRC-32 of s and of f in reading
-- order (the same as zlib.crc32) and the number of ink pixels.
--
-- The Otsu threshold compares the ratios num^2 / (w0 w1) by cross
-- multiplication, with exact integers: num and w0 w1 come from the dedicated
-- multipliers and the 94-bit cross product is subtracted serially, one bit per
-- step, with a 70-bit adder. Python uses double precision, so on an almost
-- exact tie they could pick different thresholds. The test measures it.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity preprocess is
  generic (
    WIDTH  : natural := 116;
    HEIGHT : natural := 116;
    R      : natural := 19    -- max(2, max(WIDTH, HEIGHT) / 6)
  );
  port (
    clk       : in  std_logic;
    new_frame : in  std_logic;                 -- pulse: a frame begins
    pix       : in  std_logic_vector(7 downto 0);
    pix_val   : in  std_logic;
    done      : out std_logic;                 -- pulse: results ready
    t_used    : out unsigned(7 downto 0);      -- threshold applied to the mask
    t_new     : out unsigned(7 downto 0);      -- Otsu threshold of this frame
    contrast  : out std_logic;                 -- has_contrast of t_new
    c_used    : out std_logic;                 -- has_contrast of t_used (stage 4)
    crc_s     : out std_logic_vector(31 downto 0);
    crc_f     : out std_logic_vector(31 downto 0);
    n_ink     : out unsigned(13 downto 0);
    m_addr    : in  unsigned(13 downto 0);     -- mask read (1 clock)
    m_data    : out std_logic;
    n_we      : in  std_logic;                 -- write port for normalize.vhd (stage 4),
    n_wa      : in  unsigned(13 downto 0);     -- only while this module is idle
    n_wd      : in  std_logic
  );
end entity;

architecture rtl of preprocess is
  constant N_PIX : natural := WIDTH * HEIGHT;
  constant C_MIN : natural := 12;               -- MIN_CONTRAST

  function crc8(c : std_logic_vector(31 downto 0); b : unsigned(7 downto 0)) return std_logic_vector is
    variable x : std_logic_vector(31 downto 0) := c xor (x"000000" & std_logic_vector(b));
  begin
    for i in 0 to 7 loop
      if x(0) = '1' then
        x := ('0' & x(31 downto 1)) xor x"EDB88320";
      else
        x := '0' & x(31 downto 1);
      end if;
    end loop;
    return x;
  end function;

  function min_i(a, b : integer) return integer is
  begin
    if a < b then return a; else return b; end if;
  end function;

  function max_i(a, b : integer) return integer is
  begin
    if a > b then return a; else return b; end if;
  end function;

  -- Memories (inferred as M9K blocks)
  type ram_v_t    is array (0 to 8191)  of unsigned(7 downto 0);
  type ram_col_t  is array (0 to 127)   of unsigned(13 downto 0);
  type ram_hist_t is array (0 to 255)   of unsigned(13 downto 0);
  type ram_m_t    is array (0 to 16383) of std_logic;
  signal ram_v    : ram_v_t;
  signal ram_col  : ram_col_t;
  signal ram_hist : ram_hist_t;
  signal ram_m    : ram_m_t;

  signal v_we     : std_logic := '0';
  signal v_wa, v_ra : unsigned(12 downto 0) := (others => '0');
  signal v_wd, v_q  : unsigned(7 downto 0);
  signal c_we     : std_logic := '0';
  signal c_wa, c_ra : unsigned(6 downto 0) := (others => '0');
  signal c_wd, c_q  : unsigned(13 downto 0);
  signal h_we     : std_logic := '0';
  signal h_wa, h_ra : unsigned(7 downto 0) := (others => '0');
  signal h_wd, h_q  : unsigned(13 downto 0);
  signal m_we     : std_logic := '0';
  signal m_wa     : unsigned(13 downto 0) := (others => '0');
  signal m_wd     : std_logic := '0';
  signal mw_en, mw_d : std_logic;              -- write port: this module or normalize
  signal mw_a     : unsigned(13 downto 0);

  -- Image input
  signal xin  : natural range 0 to WIDTH - 1 := 0;
  signal yin  : natural range 0 to HEIGHT := 0;   -- complete rows received

  -- Processor
  type state_t is (
    IDLE, CLEAR, ROW, COL, COL_WR, PIXEL, H_READ, H_ADD, DIVIDE, CALC_F, HIST_WAIT, HIST_WR,
    SV, SV_END, DIV,
    O_READ, O_HIST, O_ACC, O_SQR, O_CMP0, O_CMP, O_DEC, O_NEXT, C_TEST, C_END);
  signal state, ret : state_t := IDLE;

  signal y, x       : natural range 0 to 127 := 0;
  signal next_add   : natural range 0 to 127 := 0;  -- next row of s added to the columns
  signal next_sub   : natural range 0 to 127 := 0;  -- next row subtracted
  signal col_row    : natural range 0 to 127 := 0;
  signal subtracting : std_logic := '0';
  signal px         : natural range 0 to 127 := 0;
  signal c_add, c_sub : natural range 0 to 127 := 0;
  signal c_op_sub   : std_logic := '0';
  signal sh         : unsigned(18 downto 0) := (others => '0');  -- window sum
  signal idx        : unsigned(13 downto 0) := (others => '0');  -- y * WIDTH + x

  -- Smoothing one pixel: 9 reads
  signal sv_y, sv_x : natural range 0 to 127 := 0;
  signal sv_k       : natural range 0 to 9 := 0;
  signal sv_acc     : unsigned(11 downto 0) := (others => '0');
  signal s_px       : unsigned(7 downto 0) := (others => '0');

  -- Division sh / area
  signal dv_num     : unsigned(18 downto 0) := (others => '0');
  signal dv_den     : unsigned(10 downto 0) := (others => '0');
  signal dv_rem     : unsigned(11 downto 0) := (others => '0');
  signal dv_q       : unsigned(18 downto 0) := (others => '0');
  signal dv_i       : natural range 0 to 19 := 0;

  -- Frame results
  signal f_px       : unsigned(7 downto 0) := (others => '0');
  signal crc_s_r, crc_f_r : std_logic_vector(31 downto 0) := (others => '1');
  signal stot       : unsigned(21 downto 0) := (others => '0');
  signal ink        : unsigned(13 downto 0) := (others => '0');
  signal t_frame    : unsigned(7 downto 0) := (others => '1');  -- threshold applied to this frame
  signal t_next     : unsigned(7 downto 0) := (others => '1');  -- the one for the next frame
  signal c_frame, c_next : std_logic := '0';                     -- and its contrast test

  -- Otsu
  signal t          : unsigned(7 downto 0) := (others => '0');
  -- num = s0 N - stot w0 = s0 w1 - s1 w0 is kept up to date with g = t N - stot:
  -- going from t-1 to t, num += hist[t] * g.  |num| <= 255 w0 w1 < 2^34.
  signal w0         : unsigned(13 downto 0) := (others => '0');
  signal g          : signed(22 downto 0) := (others => '0');
  signal num, bnum  : signed(34 downto 0) := (others => '0');
  signal n2, bn2    : unsigned(67 downto 0) := (others => '0');  -- num^2
  signal dd, bd     : unsigned(25 downto 0) := (others => '0');  -- w0 w1
  signal have_best  : std_logic := '0';
  signal tb         : unsigned(7 downto 0) := (others => '0');
  -- n2 bd - bn2 dd serially, from the least significant bit of bd and dd up:
  -- acc keeps the high part and nz whether any low bit shifted out was 1.
  signal acc        : signed(69 downto 0) := (others => '0');
  signal nz, phase  : std_logic := '0';
  signal k          : natural range 0 to 25 := 0;

  signal done_r     : std_logic := '0';
  signal cont_r     : std_logic := '0';
  signal t_used_r, t_new_r : unsigned(7 downto 0) := (others => '0');
  signal c_used_r   : std_logic := '0';
begin
  ------------------------------------------------------------- memories
  mw_en <= m_we or n_we;
  mw_a  <= m_wa when m_we = '1' else n_wa;
  mw_d  <= m_wd when m_we = '1' else n_wd;

  process (clk)
  begin
    if rising_edge(clk) then
      if v_we = '1' then ram_v(to_integer(v_wa)) <= v_wd; end if;
      v_q <= ram_v(to_integer(v_ra));
      if c_we = '1' then ram_col(to_integer(c_wa)) <= c_wd; end if;
      c_q <= ram_col(to_integer(c_ra));
      if h_we = '1' then ram_hist(to_integer(h_wa)) <= h_wd; end if;
      h_q <= ram_hist(to_integer(h_ra));
      if mw_en = '1' then ram_m(to_integer(mw_a)) <= mw_d; end if;
      m_data <= ram_m(to_integer(m_addr));
    end if;
  end process;

  ---------------------------------------------------- image arrival
  process (clk)
  begin
    if rising_edge(clk) then
      v_we <= '0';
      if new_frame = '1' then
        xin <= 0;
        yin <= 0;
      elsif pix_val = '1' and yin < HEIGHT then
        v_we <= '1';
        v_wa <= to_unsigned(yin mod 64, 6) & to_unsigned(xin, 7);
        v_wd <= 255 - unsigned(pix);
        if xin = WIDTH - 1 then
          xin <= 0;
          yin <= yin + 1;
        else
          xin <= xin + 1;
        end if;
      end if;
    end if;
  end process;

  ----------------------------------------------------------- processor
  process (clk)
    variable ry, rx, ny, nx : integer;
    variable fi            : integer;
    variable op            : signed(69 downto 0);
    variable ci            : std_logic;
    variable sum           : signed(70 downto 0);
    variable sqr           : signed(69 downto 0);
    variable prod          : signed(37 downto 0);
  begin
    if rising_edge(clk) then
      c_we   <= '0';
      h_we   <= '0';
      m_we   <= '0';
      done_r <= '0';

      case state is
        when IDLE =>
          null;

        when CLEAR =>  -- histogram to zero
          h_we <= '1';
          h_wa <= t;
          h_wd <= (others => '0');
          if t = 255 then
            state <= ROW;
          end if;
          t <= t + 1;

        when ROW =>  -- prepares the column sums for output row y
          if next_add <= min_i(y + R, HEIGHT - 1) then
            if yin >= min_i(next_add + 2, HEIGHT) then  -- what is needed has arrived
              col_row     <= next_add;
              subtracting <= '0';
              px          <= 0;
              state       <= COL;
            end if;
          elsif next_sub + R < y then
            col_row     <= next_sub;
            subtracting <= '1';
            px          <= 0;
            state       <= COL;
          else
            x     <= 0;
            c_add <= 0;
            c_sub <= 0;
            sh    <= (others => '0');
            state <= PIXEL;
          end if;

        when COL =>  -- adds or subtracts row col_row of s to column px
          c_ra   <= to_unsigned(px, 7);
          sv_y   <= col_row;
          sv_x   <= px;
          sv_k   <= 0;
          sv_acc <= (others => '0');
          ret    <= COL_WR;
          state  <= SV;

        when COL_WR =>
          c_we <= '1';
          c_wa <= to_unsigned(px, 7);
          if subtracting = '1' then
            c_wd <= c_q - s_px;
          elsif col_row = 0 then
            c_wd <= resize(s_px, 14);
          else
            c_wd <= c_q + s_px;
          end if;
          if px = WIDTH - 1 then
            if subtracting = '1' then
              next_sub <= next_sub + 1;
            else
              next_add <= next_add + 1;
            end if;
            state <= ROW;
          else
            px    <= px + 1;
            state <= COL;
          end if;

        when PIXEL =>  -- adjusts the horizontal window sum for pixel x
          if c_add <= min_i(x + R, WIDTH - 1) then
            c_ra     <= to_unsigned(c_add, 7);
            c_op_sub <= '0';
            c_add    <= c_add + 1;
            state    <= H_READ;
          elsif c_sub + R < x then
            c_ra     <= to_unsigned(c_sub, 7);
            c_op_sub <= '1';
            c_sub    <= c_sub + 1;
            state    <= H_READ;
          else
            state <= DIVIDE;
          end if;

        when H_READ =>  -- the column read arrives on the next clock
          state <= H_ADD;

        when H_ADD =>
          if c_op_sub = '1' then
            sh <= sh - c_q;
          else
            sh <= sh + c_q;
          end if;
          state <= PIXEL;

        when DIVIDE =>  -- local mean = sh / (ny * nx), rounded down
          ny := min_i(y + R, HEIGHT - 1) - max_i(y - R, 0) + 1;
          nx := min_i(x + R, WIDTH - 1) - max_i(x - R, 0) + 1;
          dv_num <= sh;
          dv_den <= to_unsigned(ny * nx, 11);
          dv_rem <= (others => '0');
          dv_q   <= (others => '0');
          dv_i   <= 0;
          state  <= DIV;

        when DIV =>  -- restoring division, one bit per clock
          if dv_i = 19 then
            -- quotient ready; now smooth the center pixel
            sv_y   <= y;
            sv_x   <= x;
            sv_k   <= 0;
            sv_acc <= (others => '0');
            ret    <= CALC_F;
            state  <= SV;
          else
            if (dv_rem(10 downto 0) & dv_num(18)) >= dv_den then
              dv_rem <= resize((dv_rem(10 downto 0) & dv_num(18)) - dv_den, 12);
              dv_q   <= dv_q(17 downto 0) & '1';
            else
              dv_rem <= dv_rem(10 downto 0) & dv_num(18);
              dv_q   <= dv_q(17 downto 0) & '0';
            end if;
            dv_num <= dv_num(17 downto 0) & '0';
            dv_i   <= dv_i + 1;
          end if;

        when CALC_F =>  -- f = s - mean + 128, clipped
          fi := to_integer(s_px) - to_integer(dv_q) + 128;
          if fi < 0 then
            fi := 0;
          elsif fi > 255 then
            fi := 255;
          end if;
          f_px    <= to_unsigned(fi, 8);
          crc_s_r <= crc8(crc_s_r, s_px);
          crc_f_r <= crc8(crc_f_r, to_unsigned(fi, 8));
          stot    <= stot + fi;
          m_we    <= '1';
          m_wa    <= idx;
          if fi > to_integer(t_frame) then
            m_wd <= '1';
            ink  <= ink + 1;
          else
            m_wd <= '0';
          end if;
          h_ra  <= to_unsigned(fi, 8);
          state <= HIST_WAIT;

        when HIST_WAIT =>  -- the memory reads hist[f]
          state <= HIST_WR;

        when HIST_WR =>  -- hist[f] += 1: handled below, after the case
          null;

        when SV =>  -- 9 reads of v with replicated borders; adds the previous one
          if sv_k <= 8 then
            ry   := min_i(max_i(sv_y + sv_k / 3 - 1, 0), HEIGHT - 1);
            rx   := min_i(max_i(sv_x + sv_k mod 3 - 1, 0), WIDTH - 1);
            v_ra <= to_unsigned(ry mod 64, 6) & to_unsigned(rx, 7);
          end if;
          if sv_k >= 2 then
            sv_acc <= sv_acc + v_q;
          end if;
          if sv_k = 9 then
            state <= SV_END;
          else
            sv_k <= sv_k + 1;
          end if;

        when SV_END =>  -- last read and division by 9 (by reciprocal, exact here)
          s_px  <= resize(shift_right((sv_acc + v_q) * to_unsigned(7282, 13), 16), 8);
          state <= ret;

        ---------------------------------------------------------- Otsu
        when O_READ =>
          h_ra  <= t;
          state <= O_HIST;

        when O_HIST =>  -- (read in flight)
          state <= O_ACC;

        when O_ACC =>  -- accumulates class {<= t} and leaves the histogram at zero
          h_we <= '1';
          h_wa <= t;
          h_wd <= (others => '0');
          w0   <= w0 + h_q;
          prod := signed('0' & h_q) * g;          -- modulo 2^35: num fits even if prod does not
          num  <= num + prod(34 downto 0);
          g    <= g + N_PIX;
          state <= O_SQR;

        when O_SQR =>  -- num^2 and w0 w1 (dedicated multipliers)
          if w0 = 0 or w0 = N_PIX then
            state <= O_NEXT;
          else
            sqr  := num * num;
            n2   <= unsigned(sqr(67 downto 0));
            dd   <= resize(w0 * (N_PIX - w0), 26);
            state <= O_CMP0;
          end if;

        when O_CMP0 =>
          if have_best = '0' then
            bn2       <= n2;
            bd        <= dd;
            bnum      <= num;
            tb        <= t;
            have_best <= '1';
            state     <= O_NEXT;
          else  -- n2 * bd > bn2 * dd ?
            acc   <= (others => '0');
            nz    <= '0';
            k     <= 0;
            phase <= '0';
            state <= O_CMP;
          end if;

        when O_CMP =>  -- phase 0: acc += bd(k) n2;  phase 1: acc -= dd(k) bn2 and shift
          op := (others => '0');
          ci := '0';
          if phase = '0' then
            if bd(k) = '1' then op := signed(resize(n2, 70)); end if;
          else
            if dd(k) = '1' then op := not signed(resize(bn2, 70)); ci := '1'; end if;
          end if;
          sum := (acc & '1') + (op & ci);        -- acc + op + ci in one adder
          phase <= not phase;
          if phase = '0' then
            acc <= sum(70 downto 1);
          else
            acc <= sum(70) & sum(70 downto 2);   -- arithmetic shift right
            nz  <= nz or sum(1);
            if k = 25 then
              state <= O_DEC;
            else
              k <= k + 1;
            end if;
          end if;

        when O_DEC =>  -- n2 bd - bn2 dd = acc 2^26 + (low bits) > 0 ?
          if acc(69) = '0' and (acc /= 0 or nz = '1') then
            bn2  <= n2;
            bd   <= dd;
            bnum <= num;
            tb   <= t;
          end if;
          state <= O_NEXT;

        when O_NEXT =>
          if t = 255 then
            if have_best = '1' then
              state <= C_TEST;
            else
              cont_r <= '0';
              tb     <= (others => '0');
              state  <= C_END;
            end if;
          else
            t     <= t + 1;
            state <= O_READ;
          end if;

        ------------------------------------------------- contrast test
        when C_TEST =>  -- s1 w0 - s0 w1 = -bnum >= C_MIN w0 w1 ?
          if bnum + signed(resize(bd * to_unsigned(C_MIN, 4), 36)) <= 0 then
            cont_r <= '1';
          else
            cont_r <= '0';
          end if;
          state <= C_END;

        when C_END =>
          t_used_r <= t_frame;
          t_new_r  <= tb;
          t_next   <= tb;
          c_used_r <= c_frame;
          c_next   <= cont_r;
          done_r   <= '1';
          state    <= IDLE;
      end case;

      -- Second clock of the histogram: hist[f] += 1 (the read has arrived).
      if state = HIST_WR then
        h_we <= '1';
        h_wa <= f_px;
        h_wd <= h_q + 1;
        idx  <= idx + 1;
        if x = WIDTH - 1 then
          if y = HEIGHT - 1 then
            t         <= (others => '0');
            w0        <= (others => '0');
            num       <= (others => '0');
            g         <= -signed(resize(stot, 23));
            have_best <= '0';
            state     <= O_READ;
          else
            y     <= y + 1;
            state <= ROW;
          end if;
        else
          x     <= x + 1;
          state <= PIXEL;
        end if;
      end if;

      -- A new frame restarts everything.
      if new_frame = '1' then
        y        <= 0;
        x        <= 0;
        next_add <= 0;
        next_sub <= 0;
        idx      <= (others => '0');
        crc_s_r  <= (others => '1');
        crc_f_r  <= (others => '1');
        stot     <= (others => '0');
        ink      <= (others => '0');
        t_frame  <= t_next;
        c_frame  <= c_next;
        t        <= (others => '0');
        state    <= CLEAR;
      end if;
    end if;
  end process;

  done     <= done_r;
  t_used   <= t_used_r;
  t_new    <= t_new_r;
  contrast <= cont_r;
  c_used   <= c_used_r;
  crc_s    <= not crc_s_r;
  crc_f    <= not crc_f_r;
  n_ink    <= ink;
end architecture;
