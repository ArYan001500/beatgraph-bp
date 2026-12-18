# Vivado batch script: ZedBoard (xc7z020clg484-1) system with the HLS kernel and the Zynq processing system.
# The processing system uses the ZedBoard preset shipped with Vivado (DDR3 training enabled).
# The control port is on M_AXI_GP0. Fabric clock FCLK_CLK0 = 100 MHz, the clock the kernel was synthesized for.
# Interconnect variants:
#   smc    : one AXI SmartConnect joins m_axi_gmem and m_axi_gmem1 into S_AXI_HP0 (does not fit the xc7z020 together
#            with the kernel: about 3,000 LUTs for the two-master SmartConnect);
#   axi_ic : AXI Interconnect blocks with one master each (protocol conversion only); m_axi_gmem on S_AXI_HP0 and
#            m_axi_gmem1 on S_AXI_HP2.
# Usage: vivado -mode batch -source build_zed.tcl -tclargs <ip_repo> <out_dir> <jobs> <top> <smc|axi_ic>

set ip_repo [lindex $argv 0]
set out     [lindex $argv 1]
set jobs    [lindex $argv 2]
set top     [lindex $argv 3]
set intc    [lindex $argv 4]
if {$intc == "smc"} {
    set ic {New AXI SmartConnect}; set ic2 {Auto}; set hp2 0; set s2 /ps7/S_AXI_HP0; set obj2 kernel/m_axi_gmem1
} elseif {$intc == "axi_ic"} {
    set ic {New AXI Interconnect}; set ic2 {New AXI Interconnect}; set hp2 1; set s2 /ps7/S_AXI_HP2; set obj2 ps7/S_AXI_HP2
} else { error "unknown interconnect variant $intc" }

create_project zed $out/proj -part xc7z020clg484-1
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

create_bd_design system
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
set_property CONFIG.preset {ZedBoard} $ps
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_S_AXI_HP2 $hp2] $ps
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} $ps

set k [create_bd_cell -type ip -vlnv xilinx.com:hls:${top}:1.0 kernel]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [list Clk_master {/ps7/FCLK_CLK0} Clk_slave {/ps7/FCLK_CLK0} Clk_xbar {/ps7/FCLK_CLK0} \
             Master {/ps7/M_AXI_GP0} Slave {/kernel/s_axi_control} intc_ip $ic master_apm {0}] \
    [get_bd_intf_pins kernel/s_axi_control]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [list Clk_master {/ps7/FCLK_CLK0} Clk_slave {/ps7/FCLK_CLK0} Clk_xbar {/ps7/FCLK_CLK0} \
             Master {/kernel/m_axi_gmem} Slave {/ps7/S_AXI_HP0} intc_ip $ic master_apm {0}] \
    [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [list Clk_master {/ps7/FCLK_CLK0} Clk_slave {/ps7/FCLK_CLK0} Clk_xbar {/ps7/FCLK_CLK0} \
             Master {/kernel/m_axi_gmem1} Slave $s2 intc_ip $ic2 master_apm {0}] \
    [get_bd_intf_pins $obj2]

assign_bd_address
validate_bd_design
save_bd_design

set bd [get_files system.bd]
make_wrapper -files $bd -top
add_files -norecurse [file join $out proj zed.gen sources_1 bd system hdl system_wrapper.v]
set_property top system_wrapper [current_fileset]

launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { error "synthesis failed" }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "implementation failed" }

open_run impl_1
file mkdir $out/reports
report_utilization -file $out/reports/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/reports/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out/reports/timing_summary.rpt
report_clocks -file $out/reports/clocks.rpt
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces -of_objects [get_bd_cells *]]] {
    puts "ADDR [get_property NAME $seg] [get_property OFFSET $seg] [get_property RANGE $seg]"
}
write_hw_platform -fixed -include_bit -force -file $out/system.xsa
puts "BUILD_DONE"
