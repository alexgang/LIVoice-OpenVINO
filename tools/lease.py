"""LIV 线程的会话租约（替代 WorkBuddy 时代的 session_lease.py）。

用法（A 机，MiniMax Code 每轮巡检第 0 步）：
    python tools/lease.py acquire <owner>  -> 打印 OK / BUSY <内容> / TAKEOVER <旧内容>
    python tools/lease.py beat <owner>     -> 刷新时间戳（长作业期间每 10–20 分钟一次）
    python tools/lease.py release <owner>  -> 只删自己的租约（owner 一致才删）
    python tools/lease.py show
<owner> = 本轮巡检开始时定一次的字符串，例如 liv-20261216-1030，整轮所有调用都用同一个
（每次 shell 调用的 pid 都不同，不能用 pid 当身份）。也可用环境变量 LIV_LEASE_OWNER。

规则：
- 租约文件 = 工作目录下 `.lease`，用 O_CREAT|O_EXCL 原子创建，内容 JSON {owner, pid, start, beat}。
- beat 超过 STALE_SEC（默认 2 小时）算过期，acquire 会改名归档旧租约（.lease.stale-<时间>）并接管，
  打印 TAKEOVER，调用方应从上次断点继续。
退出码：0 = 拿到/操作成功，3 = BUSY，4 = 不是自己的租约。
"""
import json
import os
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.environ.get('LIV_HOME', ROOT), '.lease')
STALE_SEC = int(os.environ.get('LIV_LEASE_STALE_SEC', 7200))


def _owner():
    o = (sys.argv[2] if len(sys.argv) > 2 else '') or os.environ.get('LIV_LEASE_OWNER', '')
    if not o:
        sys.exit('需要 owner：python tools/lease.py <cmd> <owner>（或设 LIV_LEASE_OWNER）')
    return o


def _now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def _read():
    try:
        with open(PATH, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        return {'owner': '?', 'beat_ts': 0, 'raw': 'unreadable'}


def _create(owner):
    fd = os.open(PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    rec = dict(owner=owner, host=socket.gethostname(), start=_now(), beat=_now(), beat_ts=time.time())
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(rec, f, ensure_ascii=False)
    return rec


def acquire():
    owner = _owner()
    try:
        _create(owner)
        print('OK', owner)
        return 0
    except FileExistsError:
        pass
    cur = _read() or {}
    if cur.get('owner') == owner:
        print('OK (already held)', owner)
        return 0
    age = time.time() - float(cur.get('beat_ts', 0))
    if age < STALE_SEC:
        print('BUSY', json.dumps(cur, ensure_ascii=False), f'age={age:.0f}s')
        return 3
    arch = PATH + '.stale-' + time.strftime('%Y%m%d-%H%M%S')
    os.replace(PATH, arch)
    try:
        _create(owner)
    except FileExistsError:            # 有人抢先接管
        print('BUSY', json.dumps(_read(), ensure_ascii=False))
        return 3
    print('TAKEOVER', json.dumps(cur, ensure_ascii=False), '->', arch)
    return 0


def beat():
    cur = _read()
    if not cur or cur.get('owner') != _owner():
        print('NOT_OWNER', json.dumps(cur, ensure_ascii=False))
        return 4
    cur.update(beat=_now(), beat_ts=time.time())
    tmp = PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cur, f, ensure_ascii=False)
    os.replace(tmp, PATH)
    print('BEAT', cur['beat'])
    return 0


def release():
    cur = _read()
    if not cur:
        print('NONE')
        return 0
    if cur.get('owner') != _owner():
        print('NOT_OWNER (left untouched)', json.dumps(cur, ensure_ascii=False))
        return 4
    os.remove(PATH)
    print('RELEASED')
    return 0


def show():
    print(json.dumps(_read(), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'show'
    sys.exit({'acquire': acquire, 'beat': beat, 'release': release, 'show': show}[cmd]())
