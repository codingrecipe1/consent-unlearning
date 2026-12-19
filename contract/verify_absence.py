import hashlib, json, os, sys, time
import numpy as np
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 17647
S = int(sys.argv[2]) if len(sys.argv) > 2 else 10
sha = lambda b: hashlib.sha256(b).digest()


def build(leaves):
    levels = [sorted(leaves)]
    while len(levels[-1]) > 1:
        lv, nxt = levels[-1], []
        for i in range(0, len(lv), 2):
            nxt.append(sha(b"".join(sorted([lv[i], lv[i + 1]]))) if i + 1 < len(lv) else lv[i])
        levels.append(nxt)
    return levels


def proof(levels, leaf):
    i, out = levels[0].index(leaf), []
    for lv in levels[:-1]:
        j = i ^ 1
        if j < len(lv):
            out.append(lv[j])
        i //= 2
    return out


def verify_absence(published, onchain_root, commit):
    if build(published)[-1][0] != onchain_root:
        return "root_mismatch"
    return "present" if commit in set(published) else "absent"


tester = EthereumTester(PyEVMBackend())
w3 = Web3(EthereumTesterProvider(tester))
hosp, pat = w3.eth.accounts[:2]


def deploy(name, *args):
    abi = json.load(open(f"{HERE}/build/MedConsent_sol_{name}.abi"))
    b = open(f"{HERE}/build/MedConsent_sol_{name}.bin").read().strip()
    tx = w3.eth.contract(abi=abi, bytecode=b).constructor(*args).transact({"from": hosp, "gas": 8_000_000})
    return w3.eth.contract(address=w3.eth.wait_for_transaction_receipt(tx).contractAddress, abi=abi)


def send(fn, frm):
    return w3.eth.wait_for_transaction_receipt(fn.transact({"from": frm, "gas": 8_000_000}))


rng = np.random.default_rng(0)
commits = [sha(b"patient-%d" % i + rng.bytes(16)) for i in range(N)]
assign = rng.integers(0, S, N)
members = {s: [commits[i] for i in np.where(assign == s)[0]] for s in range(S)}
c = deploy("MedConsent", S, 72 * 3600)
for s in range(S):
    send(c.functions.commitShard(s, build(members[s])[-1][0]), hosp)

cases = []
s = 3
p, q = members[s][0], members[s][1]
send(c.functions.withdrawConsent(s, p, proof(build(members[s]), p)), pat)
honest = [x for x in members[s] if x != p]
send(c.functions.recordUnlearning(s, build(honest)[-1][0], [1]), hosp)
root_now = c.functions.shards(s).call()[0]
r = verify_absence(honest, root_now, p)
cases.append(("honest unlearning: commitment absent from the recorded root", r == "absent", r))

s2 = 5
p2, q2 = members[s2][0], members[s2][1]
send(c.functions.withdrawConsent(s2, p2, proof(build(members[s2]), p2)), pat)
cheat = [x for x in members[s2] if x != q2]
send(c.functions.recordUnlearning(s2, build(cheat)[-1][0], [2]), hosp)
root_now = c.functions.shards(s2).call()[0]
r = verify_absence(cheat, root_now, p2)
cases.append(("recorded root still contains the withdrawn commitment: detected", r == "present", r))
fake_list = [x for x in cheat if x != p2]
r = verify_absence(fake_list, root_now, p2)
cases.append(("published list differs from the recorded root: detected", r == "root_mismatch", r))

timing = {}
for S_ in [1, 10, 50]:
    n_leaf = int(np.ceil(N / S_))
    leaves = commits[:n_leaf]
    root = build(leaves)[-1][0]
    t = []
    for _ in range(20):
        t0 = time.perf_counter(); verify_absence(leaves, root, commits[-1]); t.append(time.perf_counter() - t0)
    timing[str(S_)] = {"leaves": n_leaf, "ms": float(np.median(t) * 1000)}
out = {"N": N, "S": S, "cases": cases, "timing": timing}
json.dump(out, open(f"{HERE}/absence_N{N}_S{S}.json", "w"), indent=1)
for x in cases: print("PASS" if x[1] else "FAIL", x[0], x[2])
print(timing)
