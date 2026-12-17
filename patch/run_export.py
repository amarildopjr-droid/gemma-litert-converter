import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mtp_patch
mtp_patch.apply()
from litert_torch.cli import main
sys.argv = ["litert-torch"] + sys.argv[1:]
sys.exit(main())
