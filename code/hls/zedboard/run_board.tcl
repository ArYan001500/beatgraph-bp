# xsdb script: programs the ZedBoard over JTAG, runs the host program and reads the result records back from DDR.
# Usage: xsdb run_board.tcl <bitstream> <ps7_init.tcl> <elf> <res_buf addr> <res_len addr> <res_done addr> <out.bin>
# The processor is not halted while the program runs; the script waits WAIT_S seconds before the first check of
# res_done. Every later check halts the processor briefly and is reported, because a halt during a kernel call
# would add to that call's measured latency (outputs are not affected).

set bit      [lindex $argv 0]
set init     [lindex $argv 1]
set elf      [lindex $argv 2]
set buf_addr [lindex $argv 3]
set len_addr [lindex $argv 4]
set done_addr [lindex $argv 5]
set out      [lindex $argv 6]
set WAIT_S   600
set MAGIC    0x600dd00e

connect
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 3000
targets -set -nocase -filter {name =~ "xc7z020*"}
fpga -file $bit
targets -set -nocase -filter {name =~ "APU*"}
source $init
ps7_init
ps7_post_config
targets -set -nocase -filter {name =~ "*A9*#0"}
rst -processor
dow $elf
puts "RUN_START [clock seconds]"
con
after [expr {$WAIT_S * 1000}]
set checks 0
while {1} {
    stop
    after 200
    set done [mrd -value $done_addr]
    incr checks
    puts "CHECK $checks at [clock seconds]: res_done 0x[format %08x $done]"
    if {$done == $MAGIC} { break }
    if {$checks >= 20} { error "program did not finish" }
    con
    after 120000
}
set len [mrd -value $len_addr]
puts "RES_LEN $len"
mrd -bin -file $out $buf_addr $len
puts "BOARD_DONE checks $checks"
disconnect
