-- Testbench of normalize: for each mask in sim/vectors_stage4.txt (generated
-- by ref_stage4.py) it loads the mask memory, starts the normalization and
-- compares the intermediate values and the 196 inputs.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_normalize is
  generic (VECTORS : string := "sim/vectors_stage4.txt");
end entity;

architecture sim of tb_normalize is
  constant N : natural := 116 * 116;
  type ram_m_t is array (0 to 16383) of std_logic;
  type inputs_t is array (0 to 195) of natural;

  signal ram_m     : ram_m_t := (others => '0');
  signal clk       : std_logic := '0';
  signal start     : std_logic := '0';
  signal contrast  : std_logic := '0';
  signal m_addr, m_wa : unsigned(13 downto 0);
  signal m_data    : std_logic := '0';
  signal m_we, m_wd : std_logic;
  signal x_we      : std_logic;
  signal x_addr    : unsigned(7 downto 0);
  signal x_data    : unsigned(2 downto 0);
  signal busy, done, empty, overflow : std_logic;
  signal labels    : unsigned(8 downto 0);
  signal total     : unsigned(13 downto 0);
  signal y0, y1, x0, x1 : unsigned(6 downto 0);
  signal nh, nw    : unsigned(4 downto 0);
  signal n_b       : unsigned(8 downto 0);
  signal cx        : unsigned(5 downto 0);
  signal cy        : unsigned(4 downto 0);
  signal outputs   : inputs_t := (others => 0);
  signal loading   : boolean := false;
  signal load_addr : natural range 0 to 16383 := 0;
  signal load_bit  : std_logic := '0';
  signal finish    : boolean := false;
begin
  clk <= not clk after 10 ns when not finish;

  dut : entity work.normalize
    port map (clk, start, '0', contrast, m_addr, m_data, m_we, m_wa, m_wd,
              x_we, x_addr, x_data, busy, done, empty, overflow, labels, total,
              y0, y1, x0, x1, nh, nw, n_b, cx, cy);

  -- Mask memory as in preprocess.vhd: registered read.
  process (clk)
  begin
    if rising_edge(clk) then
      if loading then
        ram_m(load_addr) <= load_bit;
      elsif m_we = '1' then
        ram_m(to_integer(m_wa)) <= m_wd;
      end if;
      m_data <= ram_m(to_integer(m_addr));
      if x_we = '1' then
        outputs(to_integer(x_addr)) <= to_integer(x_data);
      end if;
    end if;
  end process;

  process
    file f : text open read_mode is VECTORS;
    variable l : line;
    variable ch : character;
    variable v : integer;
    variable expected : inputs_t;
    variable fields : inputs_t;
    variable errors : natural := 0;
    variable case_n : natural := 0;
    variable clocks : natural;
  begin
    while not endfile(f) loop
      readline(f, l);
      loading <= true;
      for i in 0 to N - 1 loop
        read(l, ch);
        load_addr <= i;
        if ch = '1' then load_bit <= '1'; else load_bit <= '0'; end if;
        wait until rising_edge(clk);
      end loop;
      loading <= false;
      readline(f, l);
      for i in 0 to 13 loop
        read(l, v);
        fields(i) := v;
      end loop;
      for i in 0 to 195 loop
        read(l, v);
        expected(i) := v;
      end loop;
      if fields(0) = 1 then contrast <= '1'; else contrast <= '0'; end if;
      wait until rising_edge(clk);
      start <= '1';
      wait until rising_edge(clk);
      start  <= '0';
      clocks := 0;
      while done /= '1' loop
        wait until rising_edge(clk);
        clocks := clocks + 1;
      end loop;
      wait until rising_edge(clk);
      if std_logic'pos(empty) - 2 /= fields(1) or std_logic'pos(overflow) - 2 /= fields(2)
         or to_integer(labels) /= fields(3) or to_integer(total) /= fields(4)
         or to_integer(y0) /= fields(5) or to_integer(y1) /= fields(6)
         or to_integer(x0) /= fields(7) or to_integer(x1) /= fields(8)
         or to_integer(nh) /= fields(9) or to_integer(nw) /= fields(10)
         or to_integer(n_b) /= fields(11) or to_integer(cx) /= fields(12)
         or to_integer(cy) /= fields(13) then
        errors := errors + 1;
        report "case " & integer'image(case_n) & ": intermediate values differ: labels "
          & integer'image(to_integer(labels)) & "/" & integer'image(fields(3))
          & " total " & integer'image(to_integer(total)) & "/" & integer'image(fields(4))
          & " box " & integer'image(to_integer(y0)) & "," & integer'image(to_integer(y1)) & ","
          & integer'image(to_integer(x0)) & "," & integer'image(to_integer(x1)) & " / "
          & integer'image(fields(5)) & "," & integer'image(fields(6)) & ","
          & integer'image(fields(7)) & "," & integer'image(fields(8))
          & " nh,nw " & integer'image(to_integer(nh)) & "," & integer'image(to_integer(nw))
          & " / " & integer'image(fields(9)) & "," & integer'image(fields(10))
          & " N " & integer'image(to_integer(n_b)) & "/" & integer'image(fields(11))
          & " c " & integer'image(to_integer(cx)) & "," & integer'image(to_integer(cy))
          & " / " & integer'image(fields(12)) & "," & integer'image(fields(13)) severity error;
      end if;
      for i in 0 to 195 loop
        if outputs(i) /= expected(i) then
          errors := errors + 1;
          report "case " & integer'image(case_n) & ": input " & integer'image(i) & " = "
            & integer'image(outputs(i)) & ", expected " & integer'image(expected(i)) severity error;
        end if;
      end loop;
      report "case " & integer'image(case_n) & ": " & integer'image(clocks) & " clocks, "
        & integer'image(to_integer(labels)) & " labels";
      case_n := case_n + 1;
    end loop;
    report "END: " & integer'image(case_n) & " masks, " & integer'image(errors) & " errors";
    finish <= true;
    wait;
  end process;
end architecture;
