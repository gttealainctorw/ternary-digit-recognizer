create_clock -name clk -period 20.000 [get_ports clk]
derive_clock_uncertainty

# Button, UARTs, LEDs and displays are asynchronous or slow: no I/O constraints.
set_false_path -from [get_ports {rst_n uart_rx_pc uart_rx_xiao}]
set_false_path -to   [get_ports {led[*] seg_n[*] sel_n[*] uart_tx_pc buzzer_n}]
