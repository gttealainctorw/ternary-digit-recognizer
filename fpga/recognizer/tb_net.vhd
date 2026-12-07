-- Testbench of digit_net: reads vectors.txt (196 inputs, 10 scores, digit and
-- margin per line, computed with Python) and compares everything bit for bit.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.net_types_pkg.all;

entity tb_net is
  generic (VECTORS : string := "vectors.txt");
end entity;

architecture sim of tb_net is
  signal clk    : std_logic := '0';
  signal start  : std_logic := '0';
  type mem_t is array (0 to 255) of unsigned(2 downto 0);
  signal mem    : mem_t := (others => (others => '0'));
  signal x_addr : unsigned(7 downto 0);
  signal x_data : unsigned(2 downto 0) := (others => '0');
  signal busy   : std_logic;
  signal done   : std_logic;
  signal digit  : unsigned(3 downto 0);
  signal margin : unsigned(ACC_WIDTH - 1 downto 0);
  signal s_sel  : natural range 0 to 9 := 0;
  signal s_val  : signed(ACC_WIDTH - 1 downto 0);
  signal finish : boolean := false;
begin
  clk <= not clk after 10 ns when not finish;  -- 50 MHz

  dut : entity work.digit_net
    port map (clk, start, x_addr, x_data, busy, done, digit, margin, s_sel, s_val);

  x_data <= mem(to_integer(x_addr)) when rising_edge(clk);

  process
    file f : text open read_mode is VECTORS;
    variable l : line;
    variable v : integer;
    variable expected : scores_t;
    variable d_exp, m_exp : integer;
    variable n, errors, clocks : natural := 0;
    variable bad : boolean;
  begin
    wait until rising_edge(clk);
    while not endfile(f) loop
      readline(f, l);
      for i in 0 to 195 loop
        read(l, v);
        mem(i) <= to_unsigned(v, 3);
      end loop;
      for c in 0 to 9 loop
        read(l, v);
        expected(c) := to_signed(v, ACC_WIDTH);
      end loop;
      read(l, d_exp);
      read(l, m_exp);

      start <= '1';
      wait until rising_edge(clk);
      start  <= '0';
      clocks := 1;
      while done /= '1' loop
        wait until rising_edge(clk);
        clocks := clocks + 1;
      end loop;

      bad := to_integer(digit) /= d_exp or to_integer(margin) /= m_exp;
      for c in 0 to 9 loop
        s_sel <= c;
        wait for 1 ns;
        bad := bad or s_val /= expected(c);
      end loop;
      if bad then
        errors := errors + 1;
        if errors <= 5 then
          report "image " & integer'image(n) & ": digit " & integer'image(to_integer(digit))
               & " (expected " & integer'image(d_exp) & "), margin " & integer'image(to_integer(margin))
               & " (expected " & integer'image(m_exp) & ")" severity warning;
        end if;
      end if;
      n := n + 1;
      wait until rising_edge(clk);
    end loop;
    report "RESULT: " & integer'image(n) & " images, " & integer'image(errors)
         & " different from Python, " & integer'image(clocks) & " clocks per image" severity note;
    finish <= true;
    wait;
  end process;
end architecture;
