-- Minimal test of the ALINX AX301 board (Cyclone IV EP4CE6F17C8).
--
-- Checks, with nothing else connected, that the clock, the pins and the
-- programming work:
--   * LEDs: running light. While KEY1..KEY3 is pressed the matching
--     LED0..LED2 lights up.
--   * Displays: the 4 on the right count seconds (0000-9999); the 2 on the
--     left show in hexadecimal the last byte received over the UART.
--   * UART (CP2102, 115200 8N1): sends back every byte it receives (echo).
--   * RESET clears the counter.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity board_test is
  port (
    clk      : in  std_logic;                     -- 50 MHz (E1)
    rst_n    : in  std_logic;                     -- RESET button, 0 = pressed
    key_n    : in  std_logic_vector(2 downto 0);  -- KEY3..KEY1, 0 = pressed
    led      : out std_logic_vector(3 downto 0);  -- 1 = on
    seg_n    : out std_logic_vector(7 downto 0);  -- DP,G,F,E,D,C,B,A; 0 = on
    sel_n    : out std_logic_vector(5 downto 0);  -- sel_n(0) = right display; 0 = active
    uart_rx  : in  std_logic;                     -- from the PC to the FPGA
    uart_tx  : out std_logic;                     -- from the FPGA to the PC
    buzzer_n : out std_logic                      -- 0 = sounds
  );
end entity;

architecture rtl of board_test is
  constant F_CLK    : natural := 50_000_000;
  constant BAUD     : natural := 115_200;
  constant CLKS_BIT : natural := F_CLK / BAUD;  -- 434 clocks per bit

  type bcd_t is array (0 to 3) of unsigned(3 downto 0);

  -- 7-segment pattern, bits g f e d c b a (1 = segment on).
  function hex7(v : unsigned(3 downto 0)) return std_logic_vector is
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
      when 10     => return "1110111";  -- A
      when 11     => return "1111100";  -- b
      when 12     => return "0111001";  -- C
      when 13     => return "1011110";  -- d
      when 14     => return "1111001";  -- E
      when others => return "1110001";  -- F
    end case;
  end function;

  -- Synchronized reset
  signal rst_sync : std_logic_vector(1 downto 0) := "00";
  signal rst      : std_logic;

  -- Seconds counter in BCD
  signal cnt_1s : natural range 0 to F_CLK - 1 := 0;
  signal bcd    : bcd_t := (others => (others => '0'));

  -- LEDs
  signal cnt_led : unsigned(22 downto 0) := (others => '0');
  signal led_r   : std_logic_vector(3 downto 0) := "0001";

  -- Display scanning
  signal cnt_scan : unsigned(14 downto 0) := (others => '0');
  signal digit   : natural range 0 to 5 := 0;
  signal nibble   : unsigned(3 downto 0);

  -- UART RX
  type rx_state_t is (RX_IDLE, RX_START, RX_DATA, RX_STOP);
  signal rx_s     : std_logic_vector(2 downto 0) := "111";
  signal rx_state : rx_state_t := RX_IDLE;
  signal rx_cnt   : natural range 0 to CLKS_BIT - 1 := 0;
  signal rx_bit   : natural range 0 to 7 := 0;
  signal rx_shift : std_logic_vector(7 downto 0) := (others => '0');
  signal rx_byte  : unsigned(7 downto 0) := (others => '0');
  signal rx_valid : std_logic := '0';

  -- UART TX (echo with a one-byte buffer)
  signal pend      : std_logic := '0';
  signal pend_byte : unsigned(7 downto 0) := (others => '0');
  signal tx_frame  : std_logic_vector(9 downto 0) := (others => '1');
  signal tx_cnt    : natural range 0 to CLKS_BIT - 1 := 0;
  signal tx_bit    : natural range 0 to 9 := 0;
  signal tx_busy   : std_logic := '0';
  signal tx_out    : std_logic := '1';
begin
  buzzer_n <= '1';  -- buzzer silent

  --------------------------------------------------------------------- reset
  process (clk)
  begin
    if rising_edge(clk) then
      rst_sync <= rst_sync(0) & rst_n;
    end if;
  end process;
  rst <= not rst_sync(1);

  ----------------------------------------------------------- seconds (BCD)
  process (clk)
    variable carry : boolean;
  begin
    if rising_edge(clk) then
      if rst = '1' then
        cnt_1s <= 0;
        bcd    <= (others => (others => '0'));
      elsif cnt_1s = F_CLK - 1 then
        cnt_1s <= 0;
        carry  := true;
        for i in 0 to 3 loop
          if carry then
            if bcd(i) = 9 then
              bcd(i) <= (others => '0');
            else
              bcd(i) <= bcd(i) + 1;
              carry  := false;
            end if;
          end if;
        end loop;
      else
        cnt_1s <= cnt_1s + 1;
      end if;
    end if;
  end process;

  -------------------------------------------------------------------- LEDs
  process (clk)
  begin
    if rising_edge(clk) then
      cnt_led <= cnt_led + 1;
      if cnt_led = (cnt_led'range => '1') then
        led_r <= led_r(2 downto 0) & led_r(3);
      end if;
    end if;
  end process;
  led <= led_r when key_n = "111" else '0' & not key_n;

  ---------------------------------------------------------------- displays
  process (clk)
  begin
    if rising_edge(clk) then
      cnt_scan <= cnt_scan + 1;
      if cnt_scan = (cnt_scan'range => '1') then
        if digit = 5 then
          digit <= 0;
        else
          digit <= digit + 1;
        end if;
      end if;
    end if;
  end process;

  with digit select nibble <=
    bcd(0)              when 0,
    bcd(1)              when 1,
    bcd(2)              when 2,
    bcd(3)              when 3,
    rx_byte(3 downto 0) when 4,
    rx_byte(7 downto 4) when others;

  process (clk)
  begin
    if rising_edge(clk) then
      seg_n         <= not ('0' & hex7(nibble));  -- decimal point off
      sel_n         <= (others => '1');
      sel_n(digit) <= '0';
    end if;
  end process;

  ----------------------------------------------------------------- UART RX
  process (clk)
  begin
    if rising_edge(clk) then
      rx_s     <= rx_s(1 downto 0) & uart_rx;
      rx_valid <= '0';
      case rx_state is
        when RX_IDLE =>
          rx_cnt <= 0;
          if rx_s(2) = '0' then
            rx_state <= RX_START;
          end if;
        when RX_START =>  -- half a bit later, confirm the start bit
          if rx_cnt = CLKS_BIT / 2 - 1 then
            rx_cnt <= 0;
            if rx_s(2) = '0' then
              rx_bit   <= 0;
              rx_state <= RX_DATA;
            else
              rx_state <= RX_IDLE;
            end if;
          else
            rx_cnt <= rx_cnt + 1;
          end if;
        when RX_DATA =>  -- sample in the middle of each bit, LSB first
          if rx_cnt = CLKS_BIT - 1 then
            rx_cnt   <= 0;
            rx_shift <= rx_s(2) & rx_shift(7 downto 1);
            if rx_bit = 7 then
              rx_state <= RX_STOP;
            else
              rx_bit <= rx_bit + 1;
            end if;
          else
            rx_cnt <= rx_cnt + 1;
          end if;
        when RX_STOP =>
          if rx_cnt = CLKS_BIT - 1 then
            rx_cnt   <= 0;
            rx_state <= RX_IDLE;
            if rx_s(2) = '1' then
              rx_byte  <= unsigned(rx_shift);
              rx_valid <= '1';
            end if;
          else
            rx_cnt <= rx_cnt + 1;
          end if;
      end case;
    end if;
  end process;

  ----------------------------------------------------------------- UART TX
  process (clk)
  begin
    if rising_edge(clk) then
      if tx_busy = '0' then
        tx_out <= '1';
        if pend = '1' then
          tx_frame <= '1' & std_logic_vector(pend_byte) & '0';
          tx_bit   <= 0;
          tx_cnt   <= 0;
          tx_busy  <= '1';
          pend     <= '0';
        end if;
      else
        tx_out <= tx_frame(tx_bit);
        if tx_cnt = CLKS_BIT - 1 then
          tx_cnt <= 0;
          if tx_bit = 9 then
            tx_busy <= '0';
          else
            tx_bit <= tx_bit + 1;
          end if;
        else
          tx_cnt <= tx_cnt + 1;
        end if;
      end if;
      -- A received byte waits until the transmitter is free.
      if rx_valid = '1' then
        pend      <= '1';
        pend_byte <= rx_byte;
      end if;
    end if;
  end process;
  uart_tx <= tx_out;
end architecture;
