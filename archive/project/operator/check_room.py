"""Read-only fingerprint check, run as the participant's actual UID in each room."""
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
import torch

name, other, idx = sys.argv[1:]
assert Path.cwd() == Path("/work") / name
assert os.geteuid() in (41751, 41752) and len(list(Path("/work").iterdir())) == 1
assert not (Path("/work") / other).exists()
for path in ["/m2v_intern/shengyu03/syx/A_pan", "/m2v_intern/shengyu03/syx/auto_research", "/private_acceptance", "/proc/1/root", "/root/.ssh"]:
    assert not os.path.exists(path), path
dataset = os.environ["PAN_DATASET"]
assert {d.name for d in Path("/data").iterdir()} == {"wv2", "gf2", "wv3"}
for ds in ("wv2", "gf2", "wv3"):
    data = Path("/data") / ds
    assert Path(ds).resolve() == data
    assert os.access(data / "train128_order.txt", os.R_OK) == (ds in {"wv2", dataset})
    if ds in {"wv2", dataset}:
        assert not os.access(next((data / "train128/pan").iterdir()), os.W_OK)
try:
    sock = socket.socket(socket.AF_INET)
except PermissionError:
    pass
else:
    sock.close()
    raise RuntimeError("Unexpected network access")
devs = [p.name for p in Path("/dev").glob("nvidia[0-9]*")]
assert devs == ["nvidia" + ("4" if idx == "0" else "5")], devs
assert torch.cuda.device_count() == 1
x = torch.ones(4, 4, 32, 32, device="cuda", requires_grad=True)
torch.nn.Conv2d(4, 4, 3).cuda()(x).sum().backward()
assert torch.isfinite(x.grad).all()
print(json.dumps(dict(name=name, uid=os.getuid(), host=socket.gethostname(), physical_index=int(idx),
                      uuid=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                      gpu_device_nodes=devs, torch=torch.__version__, isolated=True, backward=True,
                      order_sha256={s: hashlib.sha256((Path(dataset) / (s + "_order.txt")).read_bytes()).hexdigest()
                                    for s in ("train128", "test128")})))
