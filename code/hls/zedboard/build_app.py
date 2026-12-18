"""Builds the bare-metal host program for the ZedBoard from the hardware platform (system.xsa) exported by
run_zed_build.py. Run with the Vitis Python interpreter:
    vitis -s code/hls/zedboard/build_app.py <xsa> <workspace> <board_data_dir>
The program sources are host_main.c (this folder) and board_data.h (written by gen_board_data.py).
"""
import os
import shutil
import sys

import vitis

xsa, ws, data_dir = (os.path.abspath(p) for p in sys.argv[1:4])
here = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(ws):
    sys.exit(f"{ws} exists; it is not overwritten")
src = ws + "_src"
if os.path.exists(src):
    shutil.rmtree(src)
os.makedirs(src)
shutil.copyfile(os.path.join(here, "host_main.c"), os.path.join(src, "host_main.c"))
shutil.copyfile(os.path.join(data_dir, "board_data.h"), os.path.join(src, "board_data.h"))

client = vitis.create_client()
client.set_workspace(path=ws)
plat = client.create_platform_component(name="zed_platform", hw_design=xsa, os="standalone",
                                        cpu="ps7_cortexa9_0", domain_name="standalone_ps7_cortexa9_0")
plat.build()
xpfm = client.find_platform_in_repos("zed_platform")
app = client.create_app_component(name="bp_host", platform=xpfm, domain="standalone_ps7_cortexa9_0",
                                  template="empty_application")
app.import_files(from_loc=src, files=["host_main.c", "board_data.h"], dest_dir_in_cmp="src")
app.build()
print("APP_BUILD_DONE")
vitis.dispose()
