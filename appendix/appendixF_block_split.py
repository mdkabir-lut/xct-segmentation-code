# ============================================================
# Appendix F.2 - within-scan block split with gaps (Table F1)
#
# Slices of each scan are cut along z into blocks of 100 slices separated by gaps of 100 slices
# that are not used; each block is used entirely for training or for validation.
# Validation blocks: 3rd, 7th and 12th of 14 (CFRP); 3rd and 7th of 9 (FFRP-A, FFRP-O).
# Protocols A1 (CFRP), A2 (FFRP-A), A3 (FFRP-O); U-Net and SSU3+-V1; seed 42; at most 50 epochs.
# Runs are resumable (a checkpoint is written after every epoch).
#
# Usage (after Cell 1 and Cell 4 of the main notebook):
#   KF_PROTOCOLS = {"A1": dict(source=["CFRP"], target=[]), "A2": dict(source=["FFRP_Autoclave"], target=[]),
#                   "A3": dict(source=["FFRP_Oven"], target=[])}
#   %run -i appendix/appendixF_common.py
#   %run -i appendix/appendixF_block_split.py
# Output: RESULTS_ROOT/appendix_F (summary_blocks.csv and one *_log.csv per run).
# ============================================================
BLK, BGAP = 100, 100
BLOCK_VAL = {"CFRP": [2, 6, 11], "FFRP_Oven": [2, 6], "FFRP_Autoclave": [2, 6]}          # indices of the selected blocks used for validation
def block_split(domain):
    n = len(KF_VOL[domain][0]); starts = [s for s in range(0, n, BLK + BGAP) if s + BLK <= n]
    tr, va = [], []
    for k, s in enumerate(starts): (va if k in BLOCK_VAL[domain] else tr).extend(range(s, s + BLK))
    tr, va = np.array(tr), np.array(va)
    return tr, va, len(starts)

def run_b(proto, mname, seed, target_epochs):
    d = KF_PROTOCOLS[proto]["source"][0]; tag = f"{proto}_blocks_seed{seed}__{mname.replace(' ','').replace('(','').replace(')','').replace('+','p')}"
    ck_path, done = KF_OUT / f"{tag}_ckpt.pt", KF_OUT / f"{tag}.json"
    tr, va, nb_ = block_split(d)
    gap_min = min(int(np.abs(va[:, None] - tr[None, :]).min()), 10**9)
    items = [(d, int(i)) for i in tr]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); rng = np.random.RandomState(seed)
    model = KF_MODELS[mname]().to(KF_DEVICE); opt = torch.optim.Adam(model.parameters(), lr=KF_LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=KF_LR_FACTOR, patience=KF_LR_PATIENCE, min_lr=KF_MIN_LR)
    st = dict(next_ep=1, hist=[], best=-1.0, best_ep=0, no_imp=0, elapsed=0.0, stopped=False)
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=KF_DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); st = ck["st"]
        rng.set_state(ck["rng"]); torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None: torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"  [resume] {tag} from epoch {st['next_ep']}", flush=True)
    t0 = time.time()
    for ep in range(st["next_ep"], target_epochs + 1):
        if st["stopped"]: break
        model.train(); order = rng.permutation(len(items)); tl, nb = 0.0, 0
        for s in range(0, len(order), KF_BATCH):
            x, y = kf_batch(rng, [items[j] for j in order[s:s + KF_BATCH]]); x, y = x.to(KF_DEVICE), y.to(KF_DEVICE)
            out = model(x); out = out[0] if isinstance(out, (list, tuple)) else out
            loss = kf_loss(out, y); opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); nb += 1
        v = dice_macro(*kf_eval(model, d, va))
        st["hist"].append(dict(epoch=ep, train_loss=tl / max(nb, 1), val_dice=v, lr=opt.param_groups[0]["lr"])); sched.step(v)
        if v > st["best"] + 1e-6: st["best"], st["best_ep"], st["no_imp"] = v, ep, 0
        else: st["no_imp"] += 1
        if st["no_imp"] >= KF_STOP_PATIENCE: st["stopped"] = True
        st["next_ep"] = ep + 1; st["elapsed"] += time.time() - t0; t0 = time.time()
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), st=st, rng=rng.get_state(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), str(ck_path) + ".tmp")
        os.replace(str(ck_path) + ".tmp", ck_path)
        if ep == 1 or ep % 5 == 0 or ep == target_epochs: print(f"    {tag} ep {ep:2d} loss {tl/max(nb,1):.4f} val {v:.4f} | best {st['best']:.4f}@{st['best_ep']}", flush=True)
    H = pd.DataFrame(st["hist"]); H.to_csv(KF_OUT / f"{tag}_log.csv", index=False)
    res = dict(protocol=proto, domain=d, model=mname, seed=seed, n_blocks=nb_, n_train=len(tr), n_val=len(va), min_distance_train_val=gap_min,
               best_epoch=int(st["best_ep"]), val_dice_best=float(st["best"]), val_dice_last=float(H.iloc[-1].val_dice), epochs_run=len(H), stopped_early=bool(st["stopped"]), minutes=st["elapsed"] / 60)
    json.dump(res, open(done, "w"), indent=1); return res

BLOCK_RESULTS = []
for _p in KF_PROTOCOLS:
    for _m in KF_MODELS:
        print(f"\n=== {_p} | {_m} | blocks 100/100 | {KF_MAX_EPOCHS} epochs ===", flush=True)
        BLOCK_RESULTS.append(run_b(_p, _m, KF_SEED, KF_MAX_EPOCHS))
_df = pd.DataFrame(BLOCK_RESULTS); _df.to_csv(KF_OUT / "summary_blocks.csv", index=False); print(_df.to_string(index=False))
