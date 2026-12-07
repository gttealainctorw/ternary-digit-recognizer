-- Blob cleanup and normalization on the FPGA (stage 4).
--
-- Starts from the 116 x 116 ink mask that preprocess.vhd leaves in its memory
-- (f > t_used) and does the same as preprocess.remove_border,
-- preprocess.remove_far and steps 2 to 5 of preprocess.preprocess, with
-- integers. The step-by-step model is ref_stage4.py.
--
-- Blobs (8-connected components) without walking them with a stack:
--   1. Pass 1 over the rows: each ink pixel takes the provisional label of a
--      neighbor already seen (N; else NE; else W; else NW) or a new one. If NE
--      and W (or NW) carry different labels, their roots are joined: the larger
--      points to the smaller. Each label accumulates its size and its box.
--   2. From the last label to the first, each one adds its size and its box to
--      its parent's (always smaller): the roots end up with the whole blob.
--   3. Roots touching two sides are deleted; the largest is the main blob; the
--      others join if 3 d <= L or 8 size >= largest, until nothing changes.
--      Each label inherits "keep" from its parent.
--   4. Pass 2: the same labels are regenerated, pixels that are not kept are
--      erased from the mask, and the row and column projections are counted
--      for the box that leaves out 1 % of the ink on each side.
-- Normalization:
--   5. OR reduction to a longer side of 20 (b, in the free part of the mask
--      memory) with the moments N, Sx, Sy, Sxy, Syy.
--   6. Shift of each row d_y = rdiv(num (N y - Sy), den N), clipped to +-20,
--      and center of mass (cx, cy).
--   7. Each of the 196 inputs counts its 4 pixels of the 28 x 28 field,
--      looking back to the pixel of b each one comes from; they come out in order.
--
-- Own memory: one table of 512 words of 54 bits (3 M9K blocks):
--   1..383     labels: parent, size, box, state, keep
--   384..499   line buffer: label of the previous row and per-column count
--   0..19      (later) ink and shift of each row of b
-- More than 383 provisional labels (no test image gets there; the worst one,
-- pure noise, gives 375) is flagged as overflow and the output stays at zero.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity normalize is
  port (
    clk       : in  std_logic;
    start     : in  std_logic;                 -- pulse: the mask is ready
    abort     : in  std_logic;                 -- pulse: another frame begins
    contrast  : in  std_logic;                 -- has_contrast of the threshold used
    -- mask memory (inside preprocess.vhd)
    m_addr    : out unsigned(13 downto 0);     -- read, one clock
    m_data    : in  std_logic;
    m_we      : out std_logic;
    m_wa      : out unsigned(13 downto 0);
    m_wd      : out std_logic;
    -- the 196 network inputs, in order
    x_we      : out std_logic;
    x_addr    : out unsigned(7 downto 0);
    x_data    : out unsigned(2 downto 0);
    busy      : out std_logic;
    done      : out std_logic;                 -- pulse: everything written
    -- intermediate values, to compare with Python
    empty     : out std_logic;
    overflow  : out std_logic;
    labels    : out unsigned(8 downto 0);
    total     : out unsigned(13 downto 0);
    y0, y1, x0, x1 : out unsigned(6 downto 0);
    nh, nw    : out unsigned(4 downto 0);
    n_b       : out unsigned(8 downto 0);
    cx        : out unsigned(5 downto 0);
    cy        : out unsigned(4 downto 0)
  );
end entity;

architecture rtl of normalize is
  constant SIDE      : natural := 116;
  constant MAX_LABEL : natural := 383;
  constant LINE      : natural := 384;          -- address of the line buffer
  constant BASE_B    : unsigned(3 downto 0) := "1111";  -- b(y, x) at 15360 + 32 y + x

  -- Fields of a table word
  subtype F_PARENT is natural range 8 downto 0;
  subtype F_SIZE   is natural range 22 downto 9;
  subtype F_Y0     is natural range 29 downto 23;
  subtype F_Y1     is natural range 36 downto 30;
  subtype F_X0     is natural range 43 downto 37;
  subtype F_X1     is natural range 50 downto 44;
  subtype F_STATE  is natural range 52 downto 51;
  constant B_KEEP  : natural := 53;
  subtype F_LABEL  is natural range 8 downto 0;    -- line buffer
  subtype F_PCOL   is natural range 15 downto 9;
  subtype F_NY     is natural range 4 downto 0;    -- rows of b
  subtype F_D      is natural range 10 downto 5;

  constant PENDING : std_logic_vector(1 downto 0) := "00";
  constant JOINED  : std_logic_vector(1 downto 0) := "01";
  constant DELETED : std_logic_vector(1 downto 0) := "10";

  type table_t is array (0 to 511) of std_logic_vector(53 downto 0);
  signal tbl  : table_t;
  signal t_we : std_logic := '0';
  signal t_wa, t_ra : unsigned(8 downto 0) := (others => '0');
  signal t_wd, t_q  : std_logic_vector(53 downto 0) := (others => '0');

  type state_t is (
    IDLE,
    R_START, R_WAIT, R_DATA, PX_READ, PX_WAIT, PX_DATA, PX_T_WAIT, PX_T_DATA, PX_END,
    U_WAIT, U_DATA, U_JOIN, U_R_WAIT, U_R_DATA,
    V_READ, V_WAIT, V_DATA, V_P_WAIT, V_P_DATA,
    C_READ, C_WAIT, C_DATA, J_START, J_READ, J_WAIT, J_DATA, J_DEC,
    P_READ, P_WAIT, P_DATA, P_P_WAIT, P_P_DATA, P_END,
    K_READ, K_WAIT, K_DATA, K_END,
    DIV, MUL,
    Z_START, Z_L, Z_NH, Z_NW, Z_BASE,
    A_ROW, A_CELL, A_PIX, A_WAIT, A_DATA, A_B, A_ROW_END, A_ADVANCE,
    M_NUM1, M_NUM2, M_DEN1, M_DEN2, M_DN,
    S_ROW, S_T1, S_A, S_D, S_ADD, S_CX, S_CY, S_END,
    O_START, O_ROW, O_R_WAIT, O_R_DATA, O_PIX, O_P_WAIT, O_P_DATA, O_NEXTX, O_NEXTY, O_OUT);
  signal state, ret : state_t := IDLE;

  -- Passes over the mask
  signal pass2      : std_logic := '0';
  signal y, x       : unsigned(6 downto 0) := (others => '0');
  signal idx        : unsigned(13 downto 0) := (others => '0');
  signal n_lab, n2  : unsigned(8 downto 0) := (others => '0');
  signal e, other   : unsigned(8 downto 0) := (others => '0');
  signal lab_nw, lab_n, lab_ne, lab_w : unsigned(8 downto 0) := (others => '0');
  signal pcol, pcol_next : unsigned(6 downto 0) := (others => '0');
  signal prow       : unsigned(6 downto 0) := (others => '0');
  signal accum      : unsigned(13 downto 0) := (others => '0');
  signal f_1        : unsigned(13 downto 0) := (others => '0');  -- total / 100
  signal top        : unsigned(13 downto 0) := (others => '0');  -- total - total / 100
  signal got_y0, got_y1, got_x0, got_x1 : std_logic := '0';

  -- Union-find and table
  signal fa, ra, rb : unsigned(8 downto 0) := (others => '0');
  signal seeking_b  : std_logic := '0';
  signal word       : std_logic_vector(53 downto 0) := (others => '0');
  signal l          : unsigned(8 downto 0) := (others => '0');
  signal largest    : unsigned(13 downto 0) := (others => '0');
  signal cy0, cy1, cx0, cx1 : unsigned(6 downto 0) := (others => '0');  -- box of the digit
  signal changed    : std_logic := '0';
  signal j_pend, j_large : std_logic := '0';     -- J_DATA -> J_DEC
  signal j_dmax     : unsigned(6 downto 0) := (others => '0');
  signal tot        : unsigned(13 downto 0) := (others => '0');

  -- Box and reduction
  signal ly0, ly1, lx0, lx1 : unsigned(6 downto 0) := (others => '0');
  signal h, w, lm   : unsigned(6 downto 0) := (others => '0');
  signal lq         : unsigned(2 downto 0) := (others => '0');   -- L / 20
  signal lr         : unsigned(4 downto 0) := (others => '0');   -- L mod 20
  signal rnh, rnw   : unsigned(4 downto 0) := (others => '0');
  signal fy, fx     : unsigned(4 downto 0) := (others => '0');
  signal qy, ya, yb, qx, xa, xb, qx_n, r, c : unsigned(6 downto 0) := (others => '0');
  signal ry, rx, rx_n : unsigned(4 downto 0) := (others => '0');
  signal qy_n       : unsigned(6 downto 0) := (others => '0');
  signal ry_n       : unsigned(4 downto 0) := (others => '0');
  signal base_ya, row_addr : unsigned(13 downto 0) := (others => '0');
  signal b_or       : std_logic := '0';
  signal nb         : unsigned(8 downto 0) := (others => '0');
  signal sx, sy     : unsigned(12 downto 0) := (others => '0');
  signal sxy, syy   : unsigned(17 downto 0) := (others => '0');
  signal xy, yy2    : unsigned(8 downto 0) := (others => '0');
  signal ny         : unsigned(4 downto 0) := (others => '0');

  -- Arithmetic: one signed multiplier (DSP blocks) and a divider by subtraction
  signal mul_a      : signed(27 downto 0) := (others => '0');
  signal mul_b      : signed(15 downto 0) := (others => '0');
  signal prod       : signed(43 downto 0) := (others => '0');
  signal num, den   : signed(27 downto 0) := (others => '0');
  signal dn         : unsigned(35 downto 0) := (others => '0');
  signal neg        : std_logic := '0';
  signal d          : signed(5 downto 0) := (others => '0');
  signal snd        : signed(15 downto 0) := (others => '0');
  signal dv_r       : unsigned(41 downto 0) := (others => '0');
  signal dv_d       : unsigned(35 downto 0) := (others => '0');
  signal dv_q       : unsigned(7 downto 0) := (others => '0');
  signal dv_lim     : unsigned(7 downto 0) := (others => '0');
  signal dv_round   : std_logic := '0';       -- rounds: adds dv_d / 2 before dividing
  signal dv_diff    : unsigned(42 downto 0);  -- dv_r - dv_d (bit 42 is the borrow)
  signal rcx        : unsigned(5 downto 0) := (others => '0');
  signal rcy        : unsigned(4 downto 0) := (others => '0');

  -- Output
  signal k          : unsigned(7 downto 0) := (others => '0');
  signal oy, ox     : unsigned(3 downto 0) := (others => '0');
  signal dy, dx     : std_logic := '0';
  signal fys        : signed(7 downto 0) := (others => '0');
  signal dd         : signed(5 downto 0) := (others => '0');
  signal cnt        : unsigned(2 downto 0) := (others => '0');

  signal done_r, empty_r, ovf_r : std_logic := '0';

  function min_u(a, b : unsigned) return unsigned is
  begin
    if a < b then return a; else return b; end if;
  end function;

  function max_u(a, b : unsigned) return unsigned is
  begin
    if a > b then return a; else return b; end if;
  end function;
begin
  -------------------------------------------------------------- memory
  process (clk)
  begin
    if rising_edge(clk) then
      if t_we = '1' then
        tbl(to_integer(t_wa)) <= t_wd;
      end if;
      t_q  <= tbl(to_integer(t_ra));
      prod <= mul_a * mul_b;
    end if;
  end process;

  dv_diff <= ('0' & dv_r) - resize(dv_d, 43);

  ----------------------------------------------------------- processor
  process (clk)
    variable ne, ee, oo  : unsigned(8 downto 0);
    variable word_v      : std_logic_vector(53 downto 0);
    variable sides       : natural range 0 to 4;
    variable d1, d2, d3, d4 : signed(8 downto 0);
    variable side_v      : unsigned(6 downto 0);
    variable ac          : unsigned(13 downto 0);
    variable q_v         : unsigned(6 downto 0);
    variable r_v         : unsigned(5 downto 0);
    variable end_v       : unsigned(6 downto 0);
    variable a_abs       : unsigned(42 downto 0);
    variable qc          : unsigned(4 downto 0);
    variable fxs         : signed(7 downto 0);
  begin
    if rising_edge(clk) then
      t_we   <= '0';
      m_we   <= '0';
      x_we   <= '0';
      done_r <= '0';

      case state is
        when IDLE =>
          null;

        ------------------------------------------------ passes 1 and 2
        when R_START =>  -- start of a row: reads the word of column 0
          t_ra   <= to_unsigned(LINE, 9);
          x      <= (others => '0');
          lab_w  <= (others => '0');
          lab_nw <= (others => '0');
          prow   <= (others => '0');
          state  <= R_WAIT;

        when R_WAIT =>
          state <= R_DATA;

        when R_DATA =>
          if y = 0 then
            lab_n <= (others => '0');
            pcol  <= (others => '0');
          else
            lab_n <= unsigned(t_q(F_LABEL));
            pcol  <= unsigned(t_q(F_PCOL));
          end if;
          state <= PX_READ;

        when PX_READ =>  -- the pixel and the word of column x + 1 (NE neighbor)
          m_addr <= idx;
          t_ra   <= to_unsigned(LINE, 9) + x + 1;
          state  <= PX_WAIT;

        when PX_WAIT =>
          state <= PX_DATA;

        when PX_DATA =>
          if y = 0 or x = SIDE - 1 then
            ne := (others => '0');
          else
            ne := unsigned(t_q(F_LABEL));
          end if;
          lab_ne <= ne;
          if y = 0 then
            pcol_next <= (others => '0');
          else
            pcol_next <= unsigned(t_q(F_PCOL));
          end if;
          -- Word of a new label: always prepared, only the write is decided
          -- (so it does not depend on the table read, the critical path).
          word_v           := (others => '0');
          word_v(F_PARENT) := std_logic_vector(n_lab + 1);
          word_v(F_SIZE)   := std_logic_vector(to_unsigned(1, 14));
          word_v(F_Y0)     := std_logic_vector(y);
          word_v(F_Y1)     := std_logic_vector(y);
          word_v(F_X0)     := std_logic_vector(x);
          word_v(F_X1)     := std_logic_vector(x);
          t_wa <= n_lab + 1;
          t_wd <= word_v;
          if m_data = '0' then
            e     <= (others => '0');
            state <= PX_END;
          else
            -- Label of a neighbor: N is already joined to the others; without N,
            -- NW and W are already joined and only NE has to be joined to one of them.
            oo := (others => '0');
            if lab_n /= 0 then
              ee := lab_n;
            elsif ne /= 0 then
              ee := ne;
              if lab_w /= 0 then oo := lab_w; else oo := lab_nw; end if;
            elsif lab_w /= 0 then
              ee := lab_w;
            else
              ee := lab_nw;
            end if;
            other <= oo;
            if ee = 0 then  -- new label
              if pass2 = '0' then
                if n_lab = MAX_LABEL then
                  ovf_r <= '1';
                  state <= O_START;
                else
                  ee    := n_lab + 1;
                  n_lab <= ee;
                  t_we  <= '1';            -- t_wa and t_wd already prepared above
                  state <= PX_END;
                end if;
              else
                ee    := n2 + 1;
                n2    <= ee;
                t_ra  <= ee;
                state <= PX_T_WAIT;
              end if;
            else
              t_ra  <= ee;
              state <= PX_T_WAIT;
            end if;
            e <= ee;
          end if;

        when PX_T_WAIT =>
          state <= PX_T_DATA;

        when PX_T_DATA =>  -- t_q = word of label e
          if pass2 = '0' then  -- adds the pixel to the label
            word_v         := t_q;
            word_v(F_SIZE) := std_logic_vector(unsigned(t_q(F_SIZE)) + 1);
            word_v(F_Y1)   := std_logic_vector(y);
            word_v(F_X0)   := std_logic_vector(min_u(unsigned(t_q(F_X0)), x));
            word_v(F_X1)   := std_logic_vector(max_u(unsigned(t_q(F_X1)), x));
            t_we <= '1';
            t_wa <= e;
            t_wd <= word_v;
            if other /= 0 then
              fa        <= e;
              seeking_b <= '0';
              state     <= U_WAIT;   -- t_ra is already e
            else
              state <= PX_END;
            end if;
          else  -- is it kept?
            if t_q(B_KEEP) = '1' then
              prow <= prow + 1;
              pcol <= pcol + 1;
            else
              m_we <= '1';
              m_wa <= idx;
              m_wd <= '0';
            end if;
            state <= PX_END;
          end if;

        when PX_END =>  -- stores the label and the column count; advances
          t_we          <= '1';
          t_wa          <= to_unsigned(LINE, 9) + x;
          t_wd          <= (others => '0');
          t_wd(F_LABEL) <= std_logic_vector(e);
          t_wd(F_PCOL)  <= std_logic_vector(pcol);
          lab_nw <= lab_n;
          lab_n  <= lab_ne;
          lab_w  <= e;
          pcol   <= pcol_next;
          idx    <= idx + 1;
          if x = SIDE - 1 then
            if pass2 = '1' then  -- row projection
              ac := accum + prow;
              accum <= ac;
              if got_y0 = '0' and ac > f_1 then
                ly0    <= y;
                got_y0 <= '1';
              end if;
              if got_y1 = '0' and ac >= top then
                ly1    <= y;
                got_y1 <= '1';
              end if;
            end if;
            if y = SIDE - 1 then
              if pass2 = '0' then
                l     <= n_lab;
                state <= V_READ;
              else
                x     <= (others => '0');
                accum <= (others => '0');
                state <= K_READ;
              end if;
            else
              y     <= y + 1;
              state <= R_START;
            end if;
          else
            x     <= x + 1;
            state <= PX_READ;
          end if;

        ---------------------------------------------------- joining roots
        when U_WAIT =>  -- (read of fa in flight)
          state <= U_DATA;

        when U_DATA =>
          if unsigned(t_q(F_PARENT)) /= fa then  -- one level up
            fa    <= unsigned(t_q(F_PARENT));
            t_ra  <= unsigned(t_q(F_PARENT));
            state <= U_WAIT;
          elsif seeking_b = '0' then
            ra        <= fa;
            fa        <= other;
            t_ra      <= other;
            seeking_b <= '1';
            state     <= U_WAIT;
          else
            rb    <= fa;
            word  <= t_q;
            state <= U_JOIN;
          end if;

        when U_JOIN =>
          if ra = rb then
            state <= PX_END;
          elsif rb > ra then
            word_v           := word;
            word_v(F_PARENT) := std_logic_vector(ra);
            t_we  <= '1';
            t_wa  <= rb;
            t_wd  <= word_v;
            state <= PX_END;
          else
            t_ra  <= ra;
            state <= U_R_WAIT;
          end if;

        when U_R_WAIT =>
          state <= U_R_DATA;

        when U_R_DATA =>
          word_v           := t_q;
          word_v(F_PARENT) := std_logic_vector(rb);
          t_we  <= '1';
          t_wa  <= ra;
          t_wd  <= word_v;
          state <= PX_END;

        ------------------------- resolution: each label is added to its parent
        when V_READ =>
          if l = 0 then
            l       <= to_unsigned(1, 9);
            largest <= (others => '0');
            state   <= C_READ;
          else
            t_ra  <= l;
            state <= V_WAIT;
          end if;

        when V_WAIT =>
          state <= V_DATA;

        when V_DATA =>
          if unsigned(t_q(F_PARENT)) = l then
            l     <= l - 1;
            state <= V_READ;
          else
            word  <= t_q;
            t_ra  <= unsigned(t_q(F_PARENT));
            state <= V_P_WAIT;
          end if;

        when V_P_WAIT =>
          state <= V_P_DATA;

        when V_P_DATA =>
          word_v         := t_q;
          word_v(F_SIZE) := std_logic_vector(unsigned(t_q(F_SIZE)) + unsigned(word(F_SIZE)));
          word_v(F_Y0)   := std_logic_vector(min_u(unsigned(t_q(F_Y0)), unsigned(word(F_Y0))));
          word_v(F_Y1)   := std_logic_vector(max_u(unsigned(t_q(F_Y1)), unsigned(word(F_Y1))));
          word_v(F_X0)   := std_logic_vector(min_u(unsigned(t_q(F_X0)), unsigned(word(F_X0))));
          word_v(F_X1)   := std_logic_vector(max_u(unsigned(t_q(F_X1)), unsigned(word(F_X1))));
          t_we  <= '1';
          t_wa  <= unsigned(word(F_PARENT));
          t_wd  <= word_v;
          l     <= l - 1;
          state <= V_READ;

        ------------------ classification: two-sided border and main blob
        when C_READ =>
          if l > n_lab then
            if largest = 0 then
              state <= O_START;          -- no blob is left
            else
              state <= J_START;
            end if;
          else
            t_ra  <= l;
            state <= C_WAIT;
          end if;

        when C_WAIT =>
          state <= C_DATA;

        when C_DATA =>
          if unsigned(t_q(F_PARENT)) = l then
            sides := 0;
            if unsigned(t_q(F_Y0)) = 0 then sides := sides + 1; end if;
            if unsigned(t_q(F_Y1)) = SIDE - 1 then sides := sides + 1; end if;
            if unsigned(t_q(F_X0)) = 0 then sides := sides + 1; end if;
            if unsigned(t_q(F_X1)) = SIDE - 1 then sides := sides + 1; end if;
            if sides >= 2 then
              word_v          := t_q;
              word_v(F_STATE) := DELETED;
              t_we <= '1';
              t_wa <= l;
              t_wd <= word_v;
            elsif unsigned(t_q(F_SIZE)) > largest then  -- tie: the first one wins
              largest <= unsigned(t_q(F_SIZE));
              cy0     <= unsigned(t_q(F_Y0));
              cy1     <= unsigned(t_q(F_Y1));
              cx0     <= unsigned(t_q(F_X0));
              cx1     <= unsigned(t_q(F_X1));
            end if;
          end if;
          l     <= l + 1;
          state <= C_READ;

        -- Joins the nearby or large blobs until none changes. The main blob
        -- joins itself on the first round (d = 0).
        when J_START =>
          changed <= '0';
          l       <= to_unsigned(1, 9);
          state   <= J_READ;

        when J_READ =>
          if l > n_lab then
            if changed = '1' then
              state <= J_START;
            else
              l     <= to_unsigned(1, 9);
              tot   <= (others => '0');
              state <= P_READ;
            end if;
          else
            t_ra  <= l;
            state <= J_WAIT;
          end if;

        when J_WAIT =>
          state <= J_DATA;

        when J_DATA =>  -- first half: distance to the box of the main blob
          -- The joined word is always prepared; J_DEC decides whether to write it.
          word_v          := t_q;
          word_v(F_STATE) := JOINED;
          t_wa <= l;
          t_wd <= word_v;
          if unsigned(t_q(F_PARENT)) = l and t_q(F_STATE) = PENDING then
            j_pend <= '1';
          else
            j_pend <= '0';
          end if;
          -- d = max(0, y0 - cy1, cy0 - y1, x0 - cx1, cx0 - x1), as a tree
          d1 := signed(resize(unsigned(t_q(F_Y0)), 9)) - signed(resize(cy1, 9));
          d2 := signed(resize(cy0, 9)) - signed(resize(unsigned(t_q(F_Y1)), 9));
          d3 := signed(resize(unsigned(t_q(F_X0)), 9)) - signed(resize(cx1, 9));
          d4 := signed(resize(cx0, 9)) - signed(resize(unsigned(t_q(F_X1)), 9));
          if d2 > d1 then d1 := d2; end if;
          if d4 > d3 then d3 := d4; end if;
          if d3 > d1 then d1 := d3; end if;
          if d1(8) = '1' then
            j_dmax <= (others => '0');
          else
            j_dmax <= unsigned(d1(6 downto 0));
          end if;
          if unsigned(t_q(F_SIZE)) & "000" >= resize(largest, 17) then
            j_large <= '1';
          else
            j_large <= '0';
          end if;
          state <= J_DEC;

        when J_DEC =>  -- second half: does it join? (t_q is still the word of l)
          side_v := max_u(cy1 - cy0, cx1 - cx0);
          if j_pend = '1' and (resize(j_dmax, 10) * 3 <= resize(side_v, 10) + 1
                               or j_large = '1') then
            t_we    <= '1';
            cy0     <= min_u(cy0, unsigned(t_q(F_Y0)));
            cy1     <= max_u(cy1, unsigned(t_q(F_Y1)));
            cx0     <= min_u(cx0, unsigned(t_q(F_X0)));
            cx1     <= max_u(cx1, unsigned(t_q(F_X1)));
            changed <= '1';
          end if;
          l     <= l + 1;
          state <= J_READ;

        ---------------------- each label inherits "keep" from its parent
        when P_READ =>
          if l > n_lab then
            state <= P_END;
          else
            t_ra  <= l;
            state <= P_WAIT;
          end if;

        when P_WAIT =>
          state <= P_DATA;

        when P_DATA =>
          if unsigned(t_q(F_PARENT)) = l then  -- root
            word_v := t_q;
            if t_q(F_STATE) = JOINED then
              word_v(B_KEEP) := '1';
              tot <= tot + unsigned(t_q(F_SIZE));
            else
              word_v(B_KEEP) := '0';
            end if;
            t_we  <= '1';
            t_wa  <= l;
            t_wd  <= word_v;
            l     <= l + 1;
            state <= P_READ;
          else
            word  <= t_q;
            t_ra  <= unsigned(t_q(F_PARENT));
            state <= P_P_WAIT;
          end if;

        when P_P_WAIT =>
          state <= P_P_DATA;

        when P_P_DATA =>
          word_v         := word;
          word_v(B_KEEP) := t_q(B_KEEP);
          t_we  <= '1';
          t_wa  <= l;
          t_wd  <= word_v;
          l     <= l + 1;
          state <= P_READ;

        when P_END =>  -- total / 100 for the box trimmed at 1 %
          if tot = 0 then
            state <= O_START;
          else
            dv_r     <= resize(tot, 42);
            dv_d     <= to_unsigned(100, 36);
            dv_q     <= (others => '0');
            dv_lim   <= (others => '1');
            dv_round <= '0';
            ret      <= K_END;   -- see K_END: starts pass 2 the first time
            state    <= DIV;
          end if;

        -------------------------------- column projection and box
        when K_READ =>
          t_ra  <= to_unsigned(LINE, 9) + x;
          state <= K_WAIT;

        when K_WAIT =>
          state <= K_DATA;

        when K_DATA =>
          ac := accum + unsigned(t_q(F_PCOL));
          accum <= ac;
          if got_x0 = '0' and ac > f_1 then
            lx0    <= x;
            got_x0 <= '1';
          end if;
          if got_x1 = '0' and ac >= top then
            lx1    <= x;
            got_x1 <= '1';
          end if;
          if x = SIDE - 1 then
            state <= Z_START;
          else
            x     <= x + 1;
            state <= K_READ;
          end if;

        when K_END =>  -- returns here from the division total / 100: pass 2
          f_1    <= resize(dv_q, 14);
          top    <= tot - resize(dv_q, 14);
          accum  <= (others => '0');
          got_y0 <= '0';
          got_y1 <= '0';
          got_x0 <= '0';
          got_x1 <= '0';
          pass2  <= '1';
          n2     <= (others => '0');
          y      <= (others => '0');
          idx    <= (others => '0');
          state  <= R_START;

        ---------------------------------------------------- subroutines
        when DIV =>  -- dv_q = dv_r / dv_d by subtraction (up to dv_lim)
          if dv_round = '1' then  -- rdiv: (a + b / 2) / b
            dv_r     <= dv_r + resize(dv_d(35 downto 1), 42);
            dv_round <= '0';
          elsif dv_diff(42) = '0' and dv_q /= dv_lim then  -- dv_r >= dv_d
            dv_r <= dv_diff(41 downto 0);
            dv_q <= dv_q + 1;
          else
            state <= ret;
          end if;

        when MUL =>  -- prod = mul_a * mul_b takes one more clock
          state <= ret;

        ------------------------------------ size of the reduction (step 2)
        when Z_START =>
          h     <= ly1 - ly0 + 1;
          w     <= lx1 - lx0 + 1;
          state <= Z_L;

        when Z_L =>  -- L = max(h, w); L / 20 and L mod 20
          lm       <= max_u(h, w);
          dv_r     <= resize(max_u(h, w), 42);
          dv_d     <= to_unsigned(20, 36);
          dv_q     <= (others => '0');
          dv_lim   <= (others => '1');
          dv_round <= '0';
          ret      <= Z_NH;
          state    <= DIV;

        when Z_NH =>  -- nh = max(1, rdiv(20 h, L))
          lq       <= dv_q(2 downto 0);
          lr       <= dv_r(4 downto 0);
          dv_r     <= resize(h & "0000", 42) + resize(h & "00", 42);
          dv_round <= '1';
          dv_d     <= resize(lm, 36);
          dv_q     <= (others => '0');
          ret      <= Z_NW;
          state    <= DIV;

        when Z_NW =>
          if dv_q = 0 then rnh <= to_unsigned(1, 5); else rnh <= dv_q(4 downto 0); end if;
          dv_r     <= resize(w & "0000", 42) + resize(w & "00", 42);
          dv_round <= '1';
          dv_d     <= resize(lm, 36);
          dv_q     <= (others => '0');
          mul_a    <= resize(signed('0' & ly0), 28);    -- y0 * 116
          mul_b    <= to_signed(SIDE, 16);
          ret      <= Z_BASE;
          state    <= DIV;

        when Z_BASE =>
          if dv_q = 0 then rnw <= to_unsigned(1, 5); else rnw <= dv_q(4 downto 0); end if;
          base_ya <= unsigned(prod(13 downto 0)) + lx0;
          fy      <= (others => '0');
          qy      <= (others => '0');
          ry      <= (others => '0');
          ya      <= (others => '0');
          nb      <= (others => '0');
          sx      <= (others => '0');
          sy      <= (others => '0');
          sxy     <= (others => '0');
          syy     <= (others => '0');
          yy2     <= (others => '0');
          state   <= A_ROW;

        ------------------- OR reduction, b and moments (steps 2 and 3)
        when A_ROW =>  -- rows [ya, yb) of the box for row fy of b
          q_v := qy + lq;
          r_v := resize(ry, 6) + lr;
          if r_v >= 20 then
            q_v := q_v + 1;
            r_v := r_v - 20;
          end if;
          qy_n <= q_v;
          ry_n <= r_v(4 downto 0);
          if fy = rnh - 1 then end_v := h; else end_v := q_v; end if;
          if end_v <= qy then end_v := qy + 1; end if;
          yb    <= end_v;
          fx    <= (others => '0');
          qx    <= (others => '0');
          rx    <= (others => '0');
          xy    <= (others => '0');
          ny    <= (others => '0');
          state <= A_CELL;

        when A_CELL =>  -- columns [xa, xb) for cell (fy, fx)
          q_v := qx + lq;
          r_v := resize(rx, 6) + lr;
          if r_v >= 20 then
            q_v := q_v + 1;
            r_v := r_v - 20;
          end if;
          qx_n <= q_v;
          rx_n <= r_v(4 downto 0);
          if fx = rnw - 1 then end_v := w; else end_v := q_v; end if;
          if end_v <= qx then end_v := qx + 1; end if;
          xb       <= end_v;
          xa       <= qx;
          c        <= qx;
          r        <= ya;
          row_addr <= base_ya;
          b_or     <= '0';
          state    <= A_PIX;

        when A_PIX =>
          m_addr <= row_addr + c;
          state  <= A_WAIT;

        when A_WAIT =>
          state <= A_DATA;

        when A_DATA =>  -- OR of the cell; one ink pixel is enough
          if m_data = '1' then
            b_or  <= '1';
            state <= A_B;
          elsif c + 1 < xb then
            c     <= c + 1;
            state <= A_PIX;
          elsif r + 1 < yb then
            r        <= r + 1;
            c        <= xa;
            row_addr <= row_addr + SIDE;
            state    <= A_PIX;
          else
            state <= A_B;
          end if;

        when A_B =>  -- stores b(fy, fx) and adds the moments
          m_we <= '1';
          m_wa <= BASE_B & fy & fx;
          m_wd <= b_or;
          if b_or = '1' then
            nb  <= nb + 1;
            sx  <= sx + fx;
            sy  <= sy + fy;
            sxy <= sxy + xy;
            syy <= syy + yy2;
            ny  <= ny + 1;
          end if;
          xy <= xy + fy;
          qx <= qx_n;
          rx <= rx_n;
          if fx = rnw - 1 then
            state <= A_ROW_END;
          else
            fx    <= fx + 1;
            state <= A_CELL;
          end if;

        when A_ROW_END =>  -- ink of the row (for the center of mass)
          t_we       <= '1';
          t_wa       <= resize(fy, 9);
          t_wd       <= (others => '0');
          t_wd(F_NY) <= std_logic_vector(ny);
          yy2 <= yy2 + (fy & '0') + 1;
          qy  <= qy_n;
          ry  <= ry_n;
          if fy = rnh - 1 then
            state <= M_NUM1;
          else
            state <= A_ADVANCE;
          end if;

        when A_ADVANCE =>  -- base_ya = (y0 + ya) * 116 + x0, adding 116
          if ya /= qy then
            ya      <= ya + 1;
            base_ya <= base_ya + SIDE;
          else
            fy    <= fy + 1;
            state <= A_ROW;
          end if;

        -------------------------------------------- second-order moments
        when M_NUM1 =>  -- N Sxy
          if nb = 0 then
            state <= O_START;
          else
            mul_a <= resize(signed('0' & sxy), 28);
            mul_b <= resize(signed('0' & nb), 16);
            ret   <= M_NUM2;
            state <= MUL;
          end if;

        when M_NUM2 =>  -- Sx Sy
          num   <= prod(27 downto 0);
          mul_a <= resize(signed('0' & sx), 28);
          mul_b <= resize(signed('0' & sy), 16);
          ret   <= M_DEN1;
          state <= MUL;

        when M_DEN1 =>  -- num = N Sxy - Sx Sy;  N Syy
          num   <= num - prod(27 downto 0);
          mul_a <= resize(signed('0' & syy), 28);
          mul_b <= resize(signed('0' & nb), 16);
          ret   <= M_DEN2;
          state <= MUL;

        when M_DEN2 =>  -- Sy Sy
          den   <= prod(27 downto 0);
          mul_a <= resize(signed('0' & sy), 28);
          mul_b <= resize(signed('0' & sy), 16);
          ret   <= M_DN;
          state <= MUL;

        when M_DN =>  -- den = N Syy - Sy^2;  den N
          den   <= den - prod(27 downto 0);
          mul_a <= den - prod(27 downto 0);
          mul_b <= resize(signed('0' & nb), 16);
          fy    <= (others => '0');
          snd   <= signed(resize(sx, 16));
          ret   <= S_ROW;
          state <= MUL;

        ------------------------------------- shear of each row (step 3)
        when S_ROW =>  -- N y
          if fy = 0 then
            dn <= unsigned(prod(35 downto 0));
          end if;
          t_ra  <= resize(fy, 9);
          mul_a <= resize(signed('0' & nb), 28);
          mul_b <= resize(signed('0' & fy), 16);
          ret   <= S_T1;
          state <= MUL;

        when S_T1 =>  -- num (N y - Sy)
          ny    <= unsigned(t_q(F_NY));
          mul_a <= num;
          mul_b <= prod(15 downto 0) - signed(resize(sy, 16));
          ret   <= S_A;
          state <= MUL;

        when S_A =>  -- d = rdiv(num (N y - Sy), den N), clipped to +-20
          if den <= 0 then
            d     <= (others => '0');
            state <= S_D;
          else
            neg      <= prod(43);
            a_abs    := unsigned(abs(resize(prod, 43)));
            dv_r     <= resize(a_abs, 42);
            dv_round <= '1';
            dv_d     <= dn;
            dv_q     <= (others => '0');
            dv_lim   <= to_unsigned(21, 8);
            ret      <= S_ADD;
            state    <= DIV;
          end if;

        when S_ADD =>
          qc := dv_q(4 downto 0);
          if qc > 20 then qc := to_unsigned(20, 5); end if;
          if neg = '1' then
            d <= -signed(resize(qc, 6));
          else
            d <= signed(resize(qc, 6));
          end if;
          state <= S_D;

        when S_D =>  -- stores d; sum x' = Sx + sum n_y (20 - d_y)
          t_we       <= '1';
          t_wa       <= resize(fy, 9);
          t_wd       <= (others => '0');
          t_wd(F_NY) <= std_logic_vector(ny);
          t_wd(F_D)  <= std_logic_vector(d);
          mul_a      <= resize(signed('0' & ny), 28);
          mul_b      <= 20 - resize(d, 16);
          ret        <= S_END;
          state      <= MUL;

        when S_END =>
          snd <= snd + prod(15 downto 0);
          if fy = rnh - 1 then
            state <= S_CX;
          else
            fy    <= fy + 1;
            state <= S_ROW;
          end if;

        -------------------------------------------- center of mass (step 4)
        when S_CX =>  -- cx = rdiv(sum x', N)
          dv_r     <= unsigned(resize(snd, 42));
          dv_round <= '1';
          dv_d     <= resize(nb, 36);
          dv_q     <= (others => '0');
          dv_lim   <= (others => '1');
          ret      <= S_CY;
          state    <= DIV;

        when S_CY =>  -- cy = rdiv(Sy, N)
          rcx      <= dv_q(5 downto 0);
          dv_r     <= resize(sy, 42);
          dv_round <= '1';
          dv_d     <= resize(nb, 36);
          dv_q     <= (others => '0');
          ret      <= O_START;
          empty_r  <= '0';
          state    <= DIV;

        --------------------------- 28 x 28 field and 2 x 2 count (step 5)
        -- Pixel (Y, X) of the field comes from b(Y - 14 + cy, X - 14 + cx - 20 + d).
        when O_START =>
          if empty_r = '0' then
            rcy <= dv_q(4 downto 0);
          end if;
          k     <= (others => '0');
          oy    <= (others => '0');
          ox    <= (others => '0');
          dy    <= '0';
          cnt   <= (others => '0');
          state <= O_ROW;

        when O_ROW =>
          fys <= signed(resize(oy & dy, 8)) - 14 + signed(resize(rcy, 8));
          if empty_r = '0'
             and signed(resize(oy & dy, 8)) - 14 + signed(resize(rcy, 8)) >= 0
             and signed(resize(oy & dy, 8)) - 14 + signed(resize(rcy, 8)) < signed(resize(rnh, 8)) then
            t_ra  <= unsigned(resize(signed(resize(oy & dy, 8)) - 14 + signed(resize(rcy, 8)), 9));
            state <= O_R_WAIT;
          else
            state <= O_NEXTY;
          end if;

        when O_R_WAIT =>
          state <= O_R_DATA;

        when O_R_DATA =>
          dd    <= signed(t_q(F_D));
          dx    <= '0';
          state <= O_PIX;

        when O_PIX =>
          fxs := signed(resize(ox & dx, 8)) - 34 + signed(resize(rcx, 8)) + resize(dd, 8);
          if fxs >= 0 and fxs < signed(resize(rnw, 8)) then
            m_addr <= BASE_B & unsigned(fys(4 downto 0)) & unsigned(fxs(4 downto 0));
            state  <= O_P_WAIT;
          else
            state <= O_NEXTX;
          end if;

        when O_P_WAIT =>
          state <= O_P_DATA;

        when O_P_DATA =>
          if m_data = '1' then
            cnt <= cnt + 1;
          end if;
          state <= O_NEXTX;

        when O_NEXTX =>
          if dx = '0' then
            dx    <= '1';
            state <= O_PIX;
          else
            state <= O_NEXTY;
          end if;

        when O_NEXTY =>
          if dy = '0' then
            dy    <= '1';
            state <= O_ROW;
          else
            state <= O_OUT;
          end if;

        when O_OUT =>  -- network input k
          x_we   <= '1';
          x_addr <= k;
          x_data <= cnt;
          cnt    <= (others => '0');
          dy     <= '0';
          if k = 195 then
            done_r <= '1';
            state  <= IDLE;
          else
            k <= k + 1;
            if ox = 13 then
              ox <= (others => '0');
              oy <= oy + 1;
            else
              ox <= ox + 1;
            end if;
            state <= O_ROW;
          end if;
      end case;

      if start = '1' then
        n_lab   <= (others => '0');
        tot     <= (others => '0');
        ly0     <= (others => '0');
        ly1     <= (others => '0');
        lx0     <= (others => '0');
        lx1     <= (others => '0');
        rnh     <= (others => '0');
        rnw     <= (others => '0');
        nb      <= (others => '0');
        rcx     <= (others => '0');
        rcy     <= (others => '0');
        empty_r <= '1';
        ovf_r   <= '0';
        pass2   <= '0';
        y       <= (others => '0');
        idx     <= (others => '0');
        if contrast = '1' then
          state <= R_START;
        else
          state <= O_START;
        end if;
      end if;
      if abort = '1' then
        state <= IDLE;
      end if;
    end if;
  end process;

  busy     <= '0' when state = IDLE else '1';
  done     <= done_r;
  empty    <= empty_r;
  overflow <= ovf_r;
  labels   <= n_lab;
  total    <= tot;
  y0       <= ly0;
  y1       <= ly1;
  x0       <= lx0;
  x1       <= lx1;
  nh       <= rnh;
  nw       <= rnw;
  n_b      <= nb;
  cx       <= rcx;
  cy       <= rcy;
end architecture;
