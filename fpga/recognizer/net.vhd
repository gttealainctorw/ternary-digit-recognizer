-- The 196 -> 256 -> 10 network, serial version: one input per clock.
--
-- The 196 inputs (0..4) live in a memory outside this module; on "start" it
-- walks through the 256 hidden neurons. For each neuron j:
--   1. reads ROM word j (masks P and N, B1, the row of W2);
--   2. over 196 clocks it requests input i from the memory and adds
--        z += x_i if P_ji = 1,   z -= x_i if N_ji = 1;
--   3. z = z + B1,  h = min(max(z, 0), 255);
--   4. score_k += h * W2_jk for the 10 classes, one per clock.
-- Then it scans the 10 scores once for the winner (the first one with the
-- highest score, like digits_classify in C) and the second highest score, and
-- pulses "done". Scores are read one at a time through s_sel: a single 10-to-1
-- selector serves both the search and the readout.
--
-- One input per clock needs no registers for the image and no popcounts: the
-- network takes about 55 000 clocks (1.1 ms at 50 MHz), nothing compared with
-- the time an image takes to arrive over the UART.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.model_pkg.all;

package net_types_pkg is
  constant ACC_WIDTH : natural := 24;  -- worst case: 22 bits (gen_vhdl.py)
  type scores_t is array (0 to 9) of signed(ACC_WIDTH - 1 downto 0);
end package;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.model_pkg.all;
use work.net_types_pkg.all;

entity digit_net is
  port (
    clk      : in  std_logic;
    start    : in  std_logic;                       -- pulse: the input is in memory
    x_addr   : out unsigned(7 downto 0);            -- requests input i (arrives one clock later)
    x_data   : in  unsigned(2 downto 0);
    busy     : out std_logic;
    done     : out std_logic;                       -- pulse: results valid
    digit    : out unsigned(3 downto 0);
    margin   : out unsigned(ACC_WIDTH - 1 downto 0);
    s_sel    : in  natural range 0 to 9;            -- score to read
    s_val    : out signed(ACC_WIDTH - 1 downto 0)
  );
end entity;

architecture rtl of digit_net is
  constant Z_WIDTH : natural := 12;  -- worst case: 10 bits

  type state_t is (IDLE, LOAD, INPUT, LAST, BIAS, LAYER2, SEARCH, SUBTRACT);

  signal state   : state_t := IDLE;
  signal j       : unsigned(7 downto 0) := (others => '0');
  signal i       : unsigned(7 downto 0) := (others => '0');
  signal q       : std_logic_vector(ROM_WIDTH - 1 downto 0) := (others => '0');
  signal p_bit, n_bit, t_val : std_logic := '0';
  signal z       : signed(Z_WIDTH - 1 downto 0) := (others => '0');
  signal h       : unsigned(7 downto 0) := (others => '0');
  signal acc     : scores_t;
  signal k       : natural range 0 to 9 := 0;
  signal best    : natural range 0 to 9 := 0;
  signal sel     : natural range 0 to 9;
  signal v       : signed(ACC_WIDTH - 1 downto 0);
  signal s1, s2  : signed(ACC_WIDTH - 1 downto 0) := (others => '0');  -- the two highest
  signal margin_r : unsigned(ACC_WIDTH - 1 downto 0) := (others => '0');
  signal done_r  : std_logic := '0';
begin
  process (clk)
    variable prod    : signed(16 downto 0);
    variable zt      : signed(Z_WIDTH - 1 downto 0);
    variable w2      : signed(7 downto 0);
  begin
    if rising_edge(clk) then
      done_r <= '0';
      t_val  <= '0';

      -- Adds the input requested on the previous clock with the sign of its weight.
      if t_val = '1' then
        if p_bit = '1' then
          z <= z + signed(resize(x_data, Z_WIDTH));
        elsif n_bit = '1' then
          z <= z - signed(resize(x_data, Z_WIDTH));
        end if;
      end if;

      case state is
        when IDLE =>
          null;

        when LOAD =>  -- synchronous ROM read: q is valid on the next clock
          q     <= ROM(to_integer(j));
          i     <= (others => '0');
          z     <= (others => '0');
          state <= INPUT;

        when INPUT =>  -- requests input i and takes its weight (P_ji, N_ji)
          p_bit <= q(to_integer(i));
          n_bit <= q(INPUTS + to_integer(i));
          t_val <= '1';
          if i = INPUTS - 1 then
            state <= LAST;
          else
            i <= i + 1;
          end if;

        when LAST =>  -- the last input is added
          state <= BIAS;

        when BIAS =>  -- z + B1, ReLU and saturation to 8 bits
          zt := z + resize(signed(q(399 downto 392)), Z_WIDTH);
          if zt < 0 then
            h <= (others => '0');
          elsif zt > 255 then
            h <= (others => '1');
          else
            h <= unsigned(zt(7 downto 0));
          end if;
          k     <= 0;
          state <= LAYER2;

        when LAYER2 =>  -- one class per clock: acc(k) += h * W2_jk
          for cl in 0 to 9 loop
            if k = cl then
              w2 := signed(q(400 + 8 * cl + 7 downto 400 + 8 * cl));
            end if;
          end loop;
          prod   := signed('0' & h) * w2;
          acc(k) <= v + resize(prod, ACC_WIDTH);
          if k /= 9 then
            k <= k + 1;
          elsif j = HIDDEN - 1 then
            k     <= 0;
            state <= SEARCH;
          else
            j     <= j + 1;
            state <= LOAD;
          end if;

        when SEARCH =>  -- v = acc(k): the highest (the first one on a tie) and the second
          if k = 0 then
            s1   <= v;
            best <= 0;
          elsif v > s1 then
            s2   <= s1;
            s1   <= v;
            best <= k;
          elsif k = 1 or v > s2 then
            s2 <= v;
          end if;
          if k = 9 then
            state <= SUBTRACT;
          else
            k <= k + 1;
          end if;

        when SUBTRACT =>
          margin_r <= unsigned(s1 - s2);
          done_r   <= '1';
          state    <= IDLE;
      end case;

      -- A new input restarts everything, wherever it is.
      if start = '1' then
        for cl in 0 to 9 loop
          acc(cl) <= to_signed(B2(cl), ACC_WIDTH);
        end loop;
        j     <= (others => '0');
        state <= LOAD;
      end if;
    end if;
  end process;

  x_addr <= i;
  busy   <= '0' when state = IDLE else '1';
  done   <= done_r;
  digit  <= to_unsigned(best, 4);
  sel    <= k when state = SEARCH or state = LAYER2 else s_sel;
  v      <= acc(sel);
  margin <= margin_r;
  s_val  <= v;
end architecture;
