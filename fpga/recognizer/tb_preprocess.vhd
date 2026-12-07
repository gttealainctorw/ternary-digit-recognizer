-- Testbench of preprocess: sends the same image twice (one pixel every 80
-- clocks, faster than over the UART) and compares with ref_preprocess.py.
-- On the first frame the mask uses t = 255 (empty); on the second, the Otsu of the first.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_preprocess is
  generic (VECTORS : string := "sim/image_pp.txt");
end entity;

architecture sim of tb_preprocess is
  constant N : natural := 116 * 116;
  type img_t is array (0 to N - 1) of natural range 0 to 255;

  signal clk       : std_logic := '0';
  signal new_frame : std_logic := '0';
  signal pix       : std_logic_vector(7 downto 0) := (others => '0');
  signal pix_val   : std_logic := '0';
  signal done      : std_logic;
  signal t_used, t_new : unsigned(7 downto 0);
  signal contrast  : std_logic;
  signal c_used    : std_logic;
  signal crc_s, crc_f : std_logic_vector(31 downto 0);
  signal n_ink     : unsigned(13 downto 0);
  signal m_addr    : unsigned(13 downto 0) := (others => '0');
  signal m_data    : std_logic;
  signal finish    : boolean := false;
begin
  clk <= not clk after 10 ns when not finish;

  dut : entity work.preprocess
    port map (clk, new_frame, pix, pix_val, done, t_used, t_new, contrast, c_used,
              crc_s, crc_f, n_ink, m_addr, m_data, '0', to_unsigned(0, 14), '0');

  process
    file f : text open read_mode is VECTORS;
    variable l : line;
    variable img : img_t;
    variable t_exp, c_exp, n1_exp, n2_exp : integer;
    variable v : integer;
    variable errors : natural := 0;
    variable clocks : natural;

    -- Reads an unsigned integer of up to 32 bits from decimal text.
    procedure read_u32(variable ln : inout line; variable r : out std_logic_vector(31 downto 0)) is
      variable c : character;
      variable ok : boolean;
      variable acc : unsigned(35 downto 0) := (others => '0');
    begin
      loop
        read(ln, c, ok);
        exit when not ok;
        if c >= '0' and c <= '9' then
          acc := resize(acc * 10 + (character'pos(c) - character'pos('0')), 36);
        elsif acc /= 0 then
          exit;
        end if;
      end loop;
      r := std_logic_vector(acc(31 downto 0));
    end procedure;

    variable cs_exp, cf_exp : std_logic_vector(31 downto 0);
  begin
    readline(f, l);
    for i in 0 to N - 1 loop
      read(l, v);
      img(i) := v;
    end loop;
    readline(f, l);
    read(l, t_exp);
    read(l, c_exp);
    read_u32(l, cs_exp);
    read_u32(l, cf_exp);
    read(l, n1_exp);
    read(l, n2_exp);

    for frame in 1 to 2 loop
      wait until rising_edge(clk);
      new_frame <= '1';
      wait until rising_edge(clk);
      new_frame <= '0';
      clocks := 0;
      for i in 0 to N - 1 loop
        pix     <= std_logic_vector(to_unsigned(img(i), 8));
        pix_val <= '1';
        wait until rising_edge(clk);
        pix_val <= '0';
        for k in 1 to 79 loop
          wait until rising_edge(clk);
        end loop;
      end loop;
      while done /= '1' loop
        wait until rising_edge(clk);
        clocks := clocks + 1;
      end loop;

      report "frame " & integer'image(frame) & ": t_new " & integer'image(to_integer(t_new))
           & " (expected " & integer'image(t_exp) & "), contrast " & std_logic'image(contrast)
           & ", ink " & integer'image(to_integer(n_ink)) & ", clocks after the last pixel "
           & integer'image(clocks);
      if to_integer(t_new) /= t_exp then
        errors := errors + 1; report "t_new differs" severity warning;
      end if;
      if (contrast = '1') /= (c_exp = 1) then
        errors := errors + 1; report "contrast differs" severity warning;
      end if;
      if crc_s /= cs_exp then
        errors := errors + 1; report "CRC of s differs" severity warning;
      end if;
      if crc_f /= cf_exp then
        errors := errors + 1; report "CRC of f differs" severity warning;
      end if;
      if (frame = 1 and to_integer(n_ink) /= n1_exp) or (frame = 2 and to_integer(n_ink) /= n2_exp) then
        errors := errors + 1; report "ink pixels differ" severity warning;
      end if;
    end loop;
    report "RESULT: " & integer'image(errors) & " differences from Python";
    finish <= true;
    wait;
  end process;
end architecture;
