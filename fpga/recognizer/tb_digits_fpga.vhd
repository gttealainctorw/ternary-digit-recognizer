-- Testbench of the whole system: sends the B6 frames of sim/vectors_top.txt
-- (generated with test_stage4.py --vectors) and compares the 5D answer byte by
-- byte with the one computed by Python.
--
-- XIAO = false: the images arrive on the PC UART, and each one waits for the
-- answer to the previous one (like test_stage4.py).
-- XIAO = true: they arrive on the XIAO port (stage 5), separated only by a
-- fixed pause, as direct_camera.ino sends them. Also:
--   * before the first one, 6000 back-to-back bytes arrive with many A5, A6,
--     B5 and B6, as if the FPGA started listening halfway through an image:
--     since there were no 2 ms of silence before, none of it may be taken for
--     frames;
--   * 3 ms after the first one (with silence, but while the FPGA is still
--     busy) another image arrives: the FPGA must drop it without answering.
--
-- Both UARTs run at 50 MHz / CLKS bits per second; with CLKS = 16 the image
-- arrives in about 2.2 million clocks, still slower than the preprocessing.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_digits_fpga is
  generic (
    VECTORS : string  := "sim/vectors_top.txt";
    CLKS    : natural := 16;
    XIAO    : boolean := false;
    PAUSE   : time    := 12 ms        -- between XIAO images
  );
end entity;

architecture sim of tb_digits_fpga is
  constant T_CLK : time := 20 ns;
  constant T_BIT : time := CLKS * T_CLK;
  constant LEN   : natural := 251;

  signal clk      : std_logic := '0';
  signal rx_pc    : std_logic := '1';   -- into the FPGA
  signal rx_xiao  : std_logic := '1';
  signal tx_pc    : std_logic;          -- out of the FPGA
  signal led      : std_logic_vector(3 downto 0);
  signal seg_n    : std_logic_vector(7 downto 0);
  signal sel_n    : std_logic_vector(5 downto 0);
  signal buzzer_n : std_logic;
  signal finish   : boolean := false;
  signal received : natural := 0;       -- complete answers
  signal img_end  : time := 0 ns;       -- when the last byte of the last image left

  function hex(c : character) return natural is
  begin
    case c is
      when '0' to '9' => return character'pos(c) - character'pos('0');
      when 'a' to 'f' => return character'pos(c) - character'pos('a') + 10;
      when others     => return character'pos(c) - character'pos('A') + 10;
    end case;
  end function;
begin
  clk <= not clk after T_CLK / 2 when not finish;

  dut : entity work.digits_fpga
    generic map (CLKS_PC => CLKS, CLKS_XIAO => CLKS)
    port map (clk, '1', led, seg_n, sel_n, rx_pc, tx_pc, rx_xiao, buzzer_n);

  ------------------------------------------------------------------ sender
  process
    file f : text open read_mode is VECTORS;
    variable l : line;
    variable frame_n : natural := 0;

    procedure send(b : natural) is
      variable bits : std_logic_vector(7 downto 0);
      variable s    : std_logic_vector(9 downto 0);
    begin
      bits := std_logic_vector(to_unsigned(b, 8));
      s := '1' & bits & '0';            -- start, 8 data bits (bit 0 first), stop
      for i in 0 to 9 loop
        if XIAO then rx_xiao <= s(i); else rx_pc <= s(i); end if;
        wait for T_BIT;
      end loop;
    end procedure;

    procedure send_image(variable li : inout line) is
      variable a, b : character;
    begin
      send(16#B6#);
      for i in 0 to 116 * 116 - 1 loop
        read(li, a);
        read(li, b);
        send(16 * hex(a) + hex(b));
      end loop;
      img_end <= now;
    end procedure;

    variable copy : line;
  begin
    wait for 1 us;                      -- let the reset pass
    if XIAO then
      for i in 0 to 1499 loop           -- half an image, no silence before
        send(16#A5#); send(16#A6#); send(16#B6#); send(16#B5#);
      end loop;
      report "half image sent (must not be taken for frames)";
      wait for PAUSE;
    end if;
    while not endfile(f) loop
      readline(f, l);
      copy := new string'(l.all);
      send_image(l);
      readline(f, l);                   -- the receiver reads the answer
      if XIAO then
        if frame_n = 0 then
          wait for 3 ms;
          send_image(copy);             -- arrives while the FPGA works: dropped
          report "extra image sent (must be discarded)";
        end if;
        wait for PAUSE;
      else
        wait until received = frame_n + 1;
      end if;
      deallocate(copy);
      frame_n := frame_n + 1;
    end loop;
    wait;
  end process;

  ---------------------------------------------------------------- receiver
  process
    file f : text open read_mode is VECTORS;
    variable l : line;
    variable c1, c2 : character;
    type resp_t is array (0 to LEN - 1) of natural;
    variable exp, rec : resp_t;
    variable v : std_logic_vector(7 downto 0);
    variable errors, frame_n : natural := 0;
  begin
    while not endfile(f) loop
      readline(f, l);                   -- the image
      readline(f, l);
      for i in 0 to LEN - 1 loop
        read(l, c1);
        read(l, c2);
        exp(i) := 16 * hex(c1) + hex(c2);
      end loop;
      -- The answer: samples each bit in its middle.
      for i in 0 to LEN - 1 loop
        wait until tx_pc = '0';
        wait for T_BIT / 2;
        for b in 0 to 7 loop
          wait for T_BIT;
          v(b) := tx_pc;
        end loop;
        wait for T_BIT;                 -- stop bit
        rec(i) := to_integer(unsigned(v));
      end loop;
      for i in 0 to LEN - 1 loop
        if rec(i) /= exp(i) then
          errors := errors + 1;
          report "frame " & integer'image(frame_n) & ", byte " & integer'image(i) & ": "
            & integer'image(rec(i)) & ", expected " & integer'image(exp(i)) severity error;
        end if;
      end loop;
      report "frame " & integer'image(frame_n) & ": digit " & integer'image(rec(216))
        & ", t_used " & integer'image(rec(1)) & ", t_new " & integer'image(rec(2))
        & "; answer complete " & time'image(now - img_end) & " after the image";
      frame_n  := frame_n + 1;
      received <= frame_n;
    end loop;
    -- Nothing else may arrive (the extra image has no answer).
    wait until tx_pc = '0' for 2 * PAUSE;
    if tx_pc = '0' then
      errors := errors + 1;
      report "one answer too many" severity error;
    end if;
    report "END: " & integer'image(frame_n) & " frames, " & integer'image(errors)
      & " bytes different";
    finish <= true;
    wait;
  end process;
end architecture;
