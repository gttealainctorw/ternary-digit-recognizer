-- Simple 8N1 UART receiver and transmitter (the same ones as the board test).

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_rx is
  generic (CLKS_BIT : natural := 434);  -- 50 MHz / 115200
  port (
    clk   : in  std_logic;
    rx    : in  std_logic;
    data  : out std_logic_vector(7 downto 0);
    valid : out std_logic                  -- one-clock pulse per byte
  );
end entity;

architecture rtl of uart_rx is
  type state_t is (IDLE, START, BITS, STOP);
  signal rx_s  : std_logic_vector(2 downto 0) := "111";
  signal state : state_t := IDLE;
  signal cnt   : natural range 0 to CLKS_BIT - 1 := 0;
  signal nbit  : natural range 0 to 7 := 0;
  signal shreg : std_logic_vector(7 downto 0) := (others => '0');
begin
  process (clk)
  begin
    if rising_edge(clk) then
      rx_s  <= rx_s(1 downto 0) & rx;
      valid <= '0';
      case state is
        when IDLE =>
          cnt <= 0;
          if rx_s(2) = '0' then
            state <= START;
          end if;
        when START =>  -- halfway through the start bit, checks that it is still 0
          if cnt = CLKS_BIT / 2 - 1 then
            cnt <= 0;
            if rx_s(2) = '0' then
              nbit  <= 0;
              state <= BITS;
            else
              state <= IDLE;
            end if;
          else
            cnt <= cnt + 1;
          end if;
        when BITS =>  -- samples the middle of each bit, LSB first
          if cnt = CLKS_BIT - 1 then
            cnt   <= 0;
            shreg <= rx_s(2) & shreg(7 downto 1);
            if nbit = 7 then
              state <= STOP;
            else
              nbit <= nbit + 1;
            end if;
          else
            cnt <= cnt + 1;
          end if;
        when STOP =>
          if cnt = CLKS_BIT - 1 then
            cnt   <= 0;
            state <= IDLE;
            if rx_s(2) = '1' then
              data  <= shreg;
              valid <= '1';
            end if;
          else
            cnt <= cnt + 1;
          end if;
      end case;
    end if;
  end process;
end architecture;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_tx is
  generic (CLKS_BIT : natural := 434);
  port (
    clk   : in  std_logic;
    data  : in  std_logic_vector(7 downto 0);
    send  : in  std_logic;                 -- pulse; ignored while busy = '1'
    busy  : out std_logic;
    tx    : out std_logic
  );
end entity;

architecture rtl of uart_tx is
  signal frame  : std_logic_vector(9 downto 0) := (others => '1');
  signal cnt    : natural range 0 to CLKS_BIT - 1 := 0;
  signal nbit   : natural range 0 to 9 := 0;
  signal busy_r : std_logic := '0';
  signal line_r : std_logic := '1';
begin
  process (clk)
  begin
    if rising_edge(clk) then
      if busy_r = '0' then
        line_r <= '1';
        if send = '1' then
          frame  <= '1' & data & '0';
          nbit   <= 0;
          cnt    <= 0;
          busy_r <= '1';
        end if;
      else
        line_r <= frame(nbit);
        if cnt = CLKS_BIT - 1 then
          cnt <= 0;
          if nbit = 9 then
            busy_r <= '0';
          else
            nbit <= nbit + 1;
          end if;
        else
          cnt <= cnt + 1;
        end if;
      end if;
    end if;
  end process;
  busy <= busy_r;
  tx   <= line_r;
end architecture;
