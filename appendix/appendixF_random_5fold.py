# ============================================================
# Appendix F.3 - random slice five-fold cross-validation (Table F2)
#
# The slices of each scan are divided at random into five groups (seed 42); in each fold one group is
# the validation set and the training set is a random subset of the other four groups of the same size
# in every fold (A2: 629 training slices, A1: 1403). U-Net and SSU3+-V1; at most 50 epochs.
# Runs are resumable (a checkpoint is written after every epoch).
#
# Usage (after Cell 1 and Cell 4 of the main notebook):
#   KF_PROTOCOLS = {"A2": dict(source=["FFRP_Autoclave"], target=[]), "A1": dict(source=["CFRP"], target=[])}
#   %run -i appendix/appendixF_common.py
#   %run -i appendix/appendixF_random_5fold.py
# Output: RESULTS_ROOT/appendix_F (summary_random_5fold.csv and one *_log.csv per run).
# ============================================================
def kf_run_ck(proto, fold, mname, mode="random"):
    cfg = KF_PROTOCOLS[proto]; tag = f"{proto}_{mode}_fold{fold}__{mname.replace(' ','').replace('(','').replace(')','').replace('+','p')}"
    done, ck_path = KF_OUT / f"{tag}.json", KF_OUT / f"{tag}_ckpt.pt"
    if done.exists(): print(f"  [skip] {tag}", flush=True); return json.load(open(done))
    rng = np.random.RandomState(KF_SEED + fold); random.seed(KF_SEED); np.random.seed(KF_SEED); torch.manual_seed(KF_SEED)
    blocks, train = {}, {}
    m_tr = min(kf_train_size(d) for d in cfg["source"])
    for d in cfg["source"]: train[d], blocks[d] = kf_split(d, fold, mode, m_tr)
    m_val = min(len(b) for b in blocks.values()); val = {d: even_subset(blocks[d], m_val) for d in blocks}
    items = [(d, int(i)) for d in cfg["source"] for i in train[d]]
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
    for ep in range(st["next_ep"], KF_MAX_EPOCHS + 1):
        if st["stopped"]: break
        model.train(); order = rng.permutation(len(items)); tl, nb = 0.0, 0
        for s in range(0, len(order), KF_BATCH):
            x, y = kf_batch(rng, [items[j] for j in order[s:s + KF_BATCH]]); x, y = x.to(KF_DEVICE), y.to(KF_DEVICE)
            out = model(x); out = out[0] if isinstance(out, (list, tuple)) else out
            loss = kf_loss(out, y); opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); nb += 1
        stats = {d: kf_eval(model, d, val[d]) for d in val}
        src_dice = dice_macro(*tuple(sum(stats[d][j] for d in cfg["source"]) for j in range(3)))
        st["hist"].append(dict(epoch=ep, train_loss=tl / max(nb, 1), source_val_dice=src_dice, lr=opt.param_groups[0]["lr"])); sched.step(src_dice)
        if src_dice > st["best"] + 1e-6: st["best"], st["best_ep"], st["no_imp"] = src_dice, ep, 0
        else: st["no_imp"] += 1
        if st["no_imp"] >= KF_STOP_PATIENCE: st["stopped"] = True
        st["next_ep"] = ep + 1; st["elapsed"] += time.time() - t0; t0 = time.time()
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), st=st, rng=rng.get_state(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), str(ck_path) + ".tmp")
        os.replace(str(ck_path) + ".tmp", ck_path)
        if ep == 1 or ep % 5 == 0 or ep == KF_MAX_EPOCHS: print(f"    {tag} ep {ep:2d} loss {tl/max(nb,1):.4f} val {src_dice:.4f} | best {st['best']:.4f}@{st['best_ep']}", flush=True)
    H = pd.DataFrame(st["hist"]); H.to_csv(KF_OUT / f"{tag}_log.csv", index=False)
    res = dict(protocol=proto, mode=mode, fold=fold, model=mname, n_train=len(items), n_val_per_domain=int(m_val), best_epoch=int(st["best_ep"]),
               source_val_dice=float(st["best"]), last_epoch_source=float(H.iloc[-1].source_val_dice), epochs_run=len(H),
               stopped_early=bool(st["stopped"]), minutes=st["elapsed"] / 60)
    json.dump(res, open(done, "w"), indent=1)
    del model, opt
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return res

R50 = []
for proto in KF_PROTOCOLS:
    for fold in range(KF_FOLDS):
        for mname in KF_MODELS:
            print(f"\n=== {proto} | fold {fold}/{KF_FOLDS} | {mname} | random split | {KF_MAX_EPOCHS} epochs ===", flush=True)
            R50.append(kf_run_ck(proto, fold, mname))
DF = pd.DataFrame(R50); DF.to_csv(KF_OUT / "summary_random_5fold.csv", index=False)
print(DF.groupby(["protocol", "model"])["source_val_dice"].agg(["mean", "std", "count"]).round(4).to_string())
print("Saved to:", KF_OUT)
