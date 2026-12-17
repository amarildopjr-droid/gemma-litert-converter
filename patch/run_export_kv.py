import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mtp_patch, kv_patch
mtp_patch.apply()
kv_patch.apply()
from importlib.metadata import entry_points
ep = [e for e in entry_points(group="console_scripts") if e.name == "litert-torch"][0]
print(f"[MTP_PATCH] usando {ep.value}", file=sys.stderr, flush=True)
sys.argv = ["litert-torch"] + sys.argv[1:]
sys.exit(ep.load()())
