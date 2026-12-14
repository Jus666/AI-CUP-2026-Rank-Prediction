# AI CUP 2026 Rank Prediction — Windows multiprocessing feature extractor
# Run via a separate Python process, not inside a Jupyter multiprocessing cell.
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
import time
import tarfile
import shutil
from pathlib import Path

import pandas as pd
import webdataset as wds

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
RANK_TO_ID = {x: i for i, x in enumerate(LEVELS)}
PER_SHARD = 1000
SEED = 42
_PARSER = None


def init_worker(base):
    global _PARSER
    sys.path.insert(0, str(base))
    from utils import SGFParseRankPrediction
    _PARSER = SGFParseRankPrediction()


def load_splits(base, mode):
    parts = []
    for level in LEVELS:
        path = base / 'training' / ('train_' + level + '.csv')
        if not path.is_file():
            raise FileNotFoundError(path)
        part = pd.read_csv(path, nrows=1000 if mode == 'trial' else None,
                           usecols=['game_id', 'rank', 'sgf_content'])
        if mode == 'trial' and len(part) != 1000:
            raise ValueError(str(path) + ' 不足 1000 局')
        if not part['rank'].eq(level).all():
            raise ValueError(str(path) + ' 含有不符檔名的 rank')
        parts.append(part[['game_id', 'rank', 'sgf_content']])
    df = pd.concat(parts, ignore_index=True)
    # Exactly match the order and train/val split in the supplied notebook.
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_val = 2000 if mode == 'trial' else 100000
    if len(df) <= n_val:
        raise ValueError('資料量不足，無法切分 train/val')
    return {'val': df.iloc[:n_val], 'train': df.iloc[n_val:]}, len(df)


def expected_keys(df, idx):
    batch = df.iloc[idx*PER_SHARD:(idx+1)*PER_SHARD]
    return [f'{r.rank}_{r.game_id}' for r in batch.itertuples(index=False)]


def verify_shard(path, expected):
    # Reading a tar.gz through the end checks readability and all expected keys.
    names = []
    with tarfile.open(path, mode='r:gz') as tf:
        for member in tf:
            if not member.isfile():
                continue
            if member.name.endswith('.features.npy'):
                names.append(member.name[:-len('.features.npy')])
            f = tf.extractfile(member)
            if f is None:
                raise ValueError('不能讀取成員: ' + member.name)
            while f.read(1024*1024):
                pass
    if names != expected:
        raise ValueError(f'棋局順序或數量不符合資料切分，實際 {len(names)} 預期 {len(expected)}')


def make_shard(args):
    base, mode, tag, idx, rows = args
    outdir = Path(base) / f'rank-features-{mode}' / tag
    final = outdir / f'{tag}-{idx:06d}.tar.gz'
    tmp = outdir / f'.{tag}-{idx:06d}.{os.getpid()}.partial'
    try:
        # Use a binary file object: avoids Windows C:\ URL handling in webdataset.gopen.
        with open(tmp, 'wb') as fh:
            with wds.TarWriter(fh, compress=True) as sink:
                for game_id, rank, sgf in rows:
                    feat, err = _PARSER.features_from_sgf_content(sgf)
                    if err is not None or feat is None:
                        raise ValueError(f'解析失敗 {game_id}: {err}')
                    if tuple(feat.shape) != (500, 19, 19):
                        raise ValueError(f'特徵維度錯誤 {game_id}: {feat.shape}')
                    sink.write({
                        '__key__': f'{rank}_{game_id}',
                        'features.npy': feat,
                        'label.txt': str(rank),
                        'rank_idx.txt': str(RANK_TO_ID[rank]),
                        'game_name.txt': str(game_id),
                    })
        verify_shard(tmp, [f'{rank}_{game_id}' for game_id,rank,_ in rows])
        os.replace(tmp, final)
        return idx, len(rows)
    finally:
        if tmp.exists():
            tmp.unlink()


def process_split(base, mode, tag, df, executor, workers):
    outdir = base / f'rank-features-{mode}' / tag
    outdir.mkdir(parents=True, exist_ok=True)
    done = outdir / '_FINISHED.txt'
    total_shards = (len(df) + PER_SHARD-1)//PER_SHARD
    expected_names = {f'{tag}-{i:06d}.tar.gz' for i in range(total_shards)}
    extras = [p.name for p in outdir.glob('*.tar.gz') if p.name not in expected_names]
    if extras:
        raise RuntimeError('存在不屬於本次資料集的分片: ' + str(extras[:3]))
    missing = []
    verified = 0
    print(f'[{tag}] 檢查既有分片（這階段會讀取壓縮檔，可能花一些時間）',flush=True)
    for i in range(total_shards):
        p = outdir / f'{tag}-{i:06d}.tar.gz'
        if not p.exists():
            missing.append(i)
            continue
        try:
            verify_shard(p, expected_keys(df, i))
        except Exception as e:
            # Never silently delete any previously completed feature file.
            raise RuntimeError(f'{p.name} 驗證失敗：{e}。請先備份並處理此分片。') from e
        verified += 1
        if verified % 50 == 0:
            print(f'[{tag}] 已驗證舊分片 {verified} 個',flush=True)
    if done.exists() and missing:
        raise RuntimeError(f'{tag} 有 _FINISHED.txt 但缺少分片，請確認資料完整')
    print(f'[{tag}] 已有 {verified}/{total_shards} 分片，待處理 {len(missing)}',flush=True)
    if not missing:
        if not done.exists():
            done.write_text(f'written={len(df)}\nfailed=0\n',encoding='utf-8')
        print(f'[{tag}] 已完成，跳過擷取',flush=True)
        return
    start = time.time()
    jobs = iter(missing)
    futures = {}
    def submit_one():
        try: i = next(jobs)
        except StopIteration: return False
        records = list(df.iloc[i*PER_SHARD:(i+1)*PER_SHARD]
                       .itertuples(index=False,name=None))
        fut = executor.submit(make_shard, (str(base),mode,tag,i,records))
        futures[fut] = i
        return True
    for _ in range(min(workers*2,len(missing))): submit_one()
    completed = 0
    while futures:
        done_futs, _ = cf.wait(futures, return_when=cf.FIRST_COMPLETED)
        for fut in done_futs:
            i = futures.pop(fut)
            try: fut.result()
            except Exception as e:
                raise RuntimeError(f'[{tag}] 分片 {i:06d} 失敗：{e}') from e
            completed += 1
            if completed % 5 == 0 or completed == len(missing):
                done_count = verified+completed
                elapsed = (time.time()-start)/60
                speed = completed/elapsed if elapsed else 0
                eta = (len(missing)-completed)/speed if speed else 0
                print(f'[{tag}] {done_count}/{total_shards} 分片 '
                      f'({100*done_count/total_shards:.1f}%)，這次完成 {completed}，'
                      f'已花 {elapsed:.1f} 分，估剩 {eta:.1f} 分',flush=True)
            submit_one()
    done.write_text(f'written={len(df)}\nfailed=0\n',encoding='utf-8')
    print(f'[{tag}] 完成 {len(df):,} 局',flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--mode', choices=['trial','full'],required=True)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if not (1 <= args.workers <= 6):
        raise ValueError('建議 1～6 個進程')
    base=Path(args.base).resolve()
    print('Python:',sys.executable,'| MODE:',args.mode,'| WORKERS:',args.workers,flush=True)
    print(f'C 槽所在磁碟可用：{shutil.disk_usage(base).free/1024**3:.1f} GB',flush=True)
    splits, n = load_splits(base,args.mode)
    print(f'總資料 {n:,}；Val {len(splits["val"]):,}；Train {len(splits["train"]):,}',flush=True)
    # Spawn is required on Windows; the child processes import this module safely.
    with cf.ProcessPoolExecutor(max_workers=args.workers,
                                mp_context=mp.get_context('spawn'),
                                initializer=init_worker,
                                initargs=(str(base),)) as pool:
        for tag,df in splits.items():
            process_split(base,args.mode,tag,df,pool,args.workers)
    print('特徵擷取全部完成',flush=True)

if __name__ == '__main__':
    main()
