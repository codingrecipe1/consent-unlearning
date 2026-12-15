import hashlib, json, os, sys
import numpy as np
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4708
S = int(sys.argv[2]) if len(sys.argv) > 2 else 10
DEADLINE = 72 * 3600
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


def deploy(name, *args):
    abi = json.load(open(f"{HERE}/build/MedConsent_sol_{name}.abi"))
    b = open(f"{HERE}/build/MedConsent_sol_{name}.bin").read().strip()
    tx = w3.eth.contract(abi=abi, bytecode=b).constructor(*args).transact({"from": hosp, "gas": 8_000_000})
    return w3.eth.contract(address=w3.eth.wait_for_transaction_receipt(tx).contractAddress, abi=abi)


def send(fn, frm):
    r = w3.eth.wait_for_transaction_receipt(fn.transact({"from": frm, "gas": 8_000_000}))
    return r.gasUsed


def reverts(fn, frm, msg):
    try:
        fn.call({"from": frm})
    except Exception as e:
        return msg in str(e)
    return False


checks = []
def check(name, cond):
    checks.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name)


tester = EthereumTester(PyEVMBackend())
w3 = Web3(EthereumTesterProvider(tester))
hosp, pat, other = w3.eth.accounts[:3]

rng = np.random.default_rng(0)
commits = [sha(b"patient-%d" % i + rng.bytes(16)) for i in range(N)]
assign = rng.integers(0, S, N)
trees = [build([commits[i] for i in np.where(assign == s)[0]]) for s in range(S)]
roots = [t[-1][0] for t in trees]

c = deploy("MedConsent", S, DEADLINE)
gas = {}
g = [send(c.functions.commitShard(s, roots[s]), hosp) for s in range(S)]
gas["commitShard_per_shard"] = int(np.mean(g)); gas["commitShard_all"] = int(sum(g))
check("reject root commit from non-hospital account", reverts(c.functions.commitShard(0, roots[0]), other, "not hospital"))

M1 = Web3.keccak(text="model-v1")
gas["registerModel"] = send(c.functions.registerModel(M1), hosp)
check("model valid right after registration", c.functions.isModelValid(M1).call())

p = int(np.where(assign == 3)[0][0]); s = 3
pf = proof(trees[s], commits[p])
gas["withdrawConsent"] = send(c.functions.withdrawConsent(s, commits[p], pf), pat)
gas["proof_length"] = len(pf)
check("existing model valid within deadline after withdrawal", c.functions.isModelValid(M1).call())
check("reject duplicate withdrawal of same commitment", reverts(c.functions.withdrawConsent(s, commits[p], pf), pat, "already withdrawn"))
q = int(np.where(assign == 3)[0][1])
bad = proof(trees[s], commits[q]); bad[0] = sha(b"x")
check("reject invalid inclusion proof", reverts(c.functions.withdrawConsent(s, commits[q], bad), pat, "not in shard"))
r_other = int(np.where(assign == 5)[0][0])
check("reject withdrawal against wrong shard", reverts(c.functions.withdrawConsent(s, commits[r_other], proof(trees[5], commits[r_other])), pat, "not in shard"))

tester.time_travel(tester.get_block_by_number("latest")["timestamp"] + DEADLINE + 10); tester.mine_blocks(1)
check("model invalid when a withdrawal is overdue", not c.functions.isModelValid(M1).call())

new_leaves = [commits[i] for i in np.where(assign == s)[0] if i != p]
new_root = build(new_leaves)[-1][0]
check("reject unlearning record from non-hospital account", reverts(c.functions.recordUnlearning(s, new_root, [1]), other, "not hospital"))
check("reject unlearning record with unchanged root", reverts(c.functions.recordUnlearning(s, roots[s], [1]), hosp, "root unchanged"))
gas["recordUnlearning_1"] = send(c.functions.recordUnlearning(s, new_root, [1]), hosp)
check("stale model stays invalid after unlearning", not c.functions.isModelValid(M1).call())
M2 = Web3.keccak(text="model-v2")
send(c.functions.registerModel(M2), hosp)
check("model registered after unlearning is valid", c.functions.isModelValid(M2).call())
check("model stores shard versions", c.functions.modelVersions(M2).call()[s] == 2)

s2 = 7
ids7 = [int(i) for i in np.where(assign == s2)[0][:10]]
gw = [send(c.functions.withdrawConsent(s2, commits[i], proof(trees[s2], commits[i])), pat) for i in ids7]
req_ids = list(range(2, 12))
check("reject partial resolution of pending withdrawals", reverts(c.functions.recordUnlearning(s2, sha(b"r"), req_ids[:5]), hosp, "must resolve all pending"))
nr = build([commits[i] for i in np.where(assign == s2)[0] if i not in ids7])[-1][0]
gas["recordUnlearning_10_batch"] = send(c.functions.recordUnlearning(s2, nr, req_ids), hosp)
check("reject reuse of request IDs", reverts(c.functions.recordUnlearning(s2, sha(b"z"), req_ids), hosp, "must resolve all pending"))
gas["isModelValid_view_estimate"] = c.functions.isModelValid(M2).estimate_gas()

pp = deploy("PerPatientConsent")
g1 = send(pp.functions.registerConsent(commits[0]), hosp)
send(pp.functions.registerConsent(commits[1]), hosp)
g2 = send(pp.functions.registerConsent(commits[2]), hosp)
gas["per_patient_register_1"] = g2
gas["per_patient_register_N"] = g2 * N
gas["per_patient_withdraw_1"] = send(pp.functions.withdrawConsent(commits[0]), hosp)

out = {"N": N, "S": S, "deadline_sec": DEADLINE, "gas": gas, "checks": checks}
json.dump(out, open(f"{HERE}/medconsent_gas_N{N}_S{S}.json", "w"), indent=1)
print(json.dumps(gas, indent=1))
print(f"{sum(x for _, x in checks)}/{len(checks)} passed")
