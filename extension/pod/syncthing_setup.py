"""Connect a pod's results folder to your PC with Syncthing, one way: pod -> PC.

Only results travel: extension_results/final/pods/<pod>/ is "send only" on the pod and
"receive only" on the PC, so nothing on the PC can change what the pod wrote. One folder per
pod (folder id ksad-results-<pod>), so several pods never write into the same folder.

Syncthing must be running on both machines. You only copy the two device IDs:

    1. on the pod:  python3 extension/pod/syncthing_setup.py id            -> POD-ID
    2. on the PC:   python extension/pod/syncthing_setup.py id             -> PC-ID
    3. on the pod:  python3 extension/pod/syncthing_setup.py pod --peer PC-ID --pod pod1
    4. on the PC:   python extension/pod/syncthing_setup.py pc --peer POD-ID --pod pod1
    5. either:      python extension/pod/syncthing_setup.py check --pod pod1

The script talks to the local Syncthing through its REST API. The API key is read from
Syncthing's own config.xml each time (or from --api-key / STGUIAPIKEY); it is never printed
or written anywhere. Only the Python standard library is used.
"""

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "extension_results" / "final" / "pods"
STIGNORE = ["// written by extension/pod/syncthing_setup.py", "*.tmp", "(?d)__pycache__", "(?d).DS_Store"]


def config_candidates():
    env = os.environ.get("STHOMEDIR") or os.environ.get("STCONFDIR")
    c = [Path(env) / "config.xml"] if env else []
    home = Path.home()
    if sys.platform == "win32":
        c.append(Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local")) / "Syncthing" / "config.xml")
    elif sys.platform == "darwin":
        c.append(home / "Library" / "Application Support" / "Syncthing" / "config.xml")
    c += [home / ".local" / "state" / "syncthing" / "config.xml", home / ".config" / "syncthing" / "config.xml",
          Path("/var/syncthing/config/config.xml"), Path("/var/syncthing/config.xml")]
    return c


class Syncthing:
    def __init__(self, config=None, api_key=None, url=None):
        cfg = Path(config) if config else next((p for p in config_candidates() if p.exists()), None)
        gui_addr, tls = "127.0.0.1:8384", False
        if cfg and cfg.exists():
            gui = ET.parse(cfg).getroot().find("gui")
            if gui is not None:
                tls = gui.get("tls", "false").lower() == "true"
                gui_addr = (gui.findtext("address") or gui_addr).strip()
                api_key = api_key or (gui.findtext("apikey") or "").strip()
        api_key = api_key or os.environ.get("STGUIAPIKEY")
        if not api_key:
            sys.exit("Syncthing API key not found. Pass --config <path to config.xml> or --api-key, or set STGUIAPIKEY.")
        host, _, port = gui_addr.rpartition(":")
        if host in ("0.0.0.0", "", "[::]", "::"):
            host = "127.0.0.1"
        self.url = url or f"{'https' if tls else 'http'}://{host}:{port}"
        self._key = api_key
        self._ctx = ssl._create_unverified_context()  # local Syncthing uses a self-signed certificate
        self.config_file = cfg

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"X-API-Key": self._key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, context=self._ctx, timeout=20) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            sys.exit(f"Syncthing answered {e.code} to {method} {path}: {e.read().decode(errors='replace')[:300]}")
        except urllib.error.URLError as e:
            sys.exit(f"cannot reach Syncthing at {self.url} ({e.reason}). Is it running?")
        return json.loads(raw) if raw.strip() else None

    def my_id(self):
        return self.call("GET", "/rest/system/status")["myID"]

    def add_device(self, device_id, name, addresses):
        known = {d["deviceID"]: d for d in self.call("GET", "/rest/config/devices")}
        dev = known.get(device_id) or self.call("GET", "/rest/config/defaults/device")
        dev.update(deviceID=device_id, name=name, addresses=addresses, autoAcceptFolders=False)
        self.call("PUT", f"/rest/config/devices/{device_id}", dev)

    def add_folder(self, folder_id, label, path, ftype, devices):
        f = self.call("GET", "/rest/config/defaults/folder")
        f.update(id=folder_id, label=label, path=str(path), type=ftype,
                 devices=[{"deviceID": d} for d in devices], fsWatcherEnabled=True, fsWatcherDelayS=10,
                 rescanIntervalS=300, ignorePerms=True)
        self.call("PUT", f"/rest/config/folders/{folder_id}", f)


def normalise_id(device_id):
    d = device_id.strip().upper()
    if len(d.replace("-", "")) != 56:
        sys.exit(f"{device_id!r} does not look like a Syncthing device ID (8 groups of 7 characters)")
    return d


def folder_id(pod):
    return f"ksad-results-{pod}"


def cmd_id(st, args):
    print(st.my_id())


def cmd_pod(st, args):
    peer = normalise_id(args.peer)
    path = RESULTS / args.pod
    path.mkdir(parents=True, exist_ok=True)
    (path / ".stignore").write_text("\n".join(STIGNORE) + "\n", encoding="utf-8")
    st.add_device(peer, args.peer_name or "pc", args.address or ["dynamic"])
    st.add_folder(folder_id(args.pod), f"KernelSubspaceAD results {args.pod}", path, "sendonly", [st.my_id(), peer])
    print(f"pod side ready: folder {folder_id(args.pod)} (send only) = {path}")
    print("now run the 'pc' step on your PC with this pod's ID:", st.my_id())


def cmd_pc(st, args):
    peer = normalise_id(args.peer)
    path = Path(args.path).resolve() if args.path else RESULTS / args.pod
    path.mkdir(parents=True, exist_ok=True)
    st.add_device(peer, args.peer_name or args.pod, args.address or ["dynamic"])
    st.add_folder(folder_id(args.pod), f"KernelSubspaceAD results {args.pod}", path, "receiveonly",
                  [st.my_id(), peer])
    print(f"PC side ready: folder {folder_id(args.pod)} (receive only) = {path}")
    print("files appear once both sides are connected; check with: python extension/pod/syncthing_setup.py check "
          f"--pod {args.pod}")


def cmd_check(st, args):
    fid = folder_id(args.pod)
    folders = {f["id"]: f for f in st.call("GET", "/rest/config/folders")}
    if fid not in folders:
        sys.exit(f"folder {fid} is not set up on this machine")
    f = folders[fid]
    me = st.my_id()
    conns = st.call("GET", "/rest/system/connections")["connections"]
    print(f"folder {fid}: {f['type']}, {f['path']}")
    for d in f["devices"]:
        if d["deviceID"] == me:
            continue
        c = conns.get(d["deviceID"], {})
        how = f"{c.get('type', '')} {c.get('address', '')}".strip()
        print(f"  peer {d['deviceID'][:7]}: {'connected (' + how + ')' if c.get('connected') else 'NOT connected'}")
    s = st.call("GET", f"/rest/db/status?folder={fid}")
    print(f"  state {s.get('state')}, local files {s.get('localFiles')}, in sync {s.get('inSyncFiles')}/"
          f"{s.get('globalFiles')}, still needed {s.get('needFiles')} files, errors {s.get('errors')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="path to Syncthing's config.xml (found automatically in the usual places)")
    p.add_argument("--api-key", help="instead of reading it from config.xml")
    p.add_argument("--url", help="Syncthing GUI/API address, default from config.xml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("id", help="print this machine's device ID")
    for role in ("pod", "pc"):
        s = sub.add_parser(role, help=f"set up the {role} side")
        s.add_argument("--peer", required=True, help="device ID of the other machine")
        s.add_argument("--pod", default="pod1", help="pod name, as in run.py --pod")
        s.add_argument("--peer-name", default=None)
        s.add_argument("--address", nargs="+", default=None,
                       help="peer address(es), e.g. tcp://1.2.3.4:41234; default: dynamic (discovery and relays)")
        if role == "pc":
            s.add_argument("--path", default=None, help="default: extension_results/final/pods/<pod> in this repo")
    s = sub.add_parser("check", help="connection and sync state of a pod's folder")
    s.add_argument("--pod", default="pod1")
    args = p.parse_args()
    st = Syncthing(args.config, args.api_key, args.url)
    {"id": cmd_id, "pod": cmd_pod, "pc": cmd_pc, "check": cmd_check}[args.cmd](st, args)


if __name__ == "__main__":
    main()
