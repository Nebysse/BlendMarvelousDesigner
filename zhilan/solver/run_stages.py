# SPDX-License-Identifier: GPL-3.0-or-later
"""One isolated process per garment. Never select a solver from a project file."""
import contextlib
import faulthandler
import json
import os
from pathlib import Path
import sys
import traceback

def main(idx, avatar, folder, max_steps=None):
    stage=Path(folder)
    config=stage/'config.json'
    log_file=stage/'run_log.json'
    (stage/'lifecycle.json').write_text(json.dumps({'pid':os.getpid(),'ppid':os.getppid()}),encoding='utf8')
    with (stage/'stdout.txt').open('w',encoding='utf8',buffering=1) as log, \
         contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            faulthandler.enable(file=log)
            cfg=json.loads(config.read_text('utf8'))
            if not cfg.get('live') or cfg.get('nedo_mode') not in ('QUICK','BALANCED'):
                raise ValueError('此任务未启用实时布料模拟，请从织岚面板重新开始。')
            import nedo_live
            nedo_live.run(idx,avatar,config,stage,max_steps=int(max_steps) if max_steps else None)
            return 0
        except Exception as exc:
            traceback.print_exc()
            if not log_file.exists():
                log_file.write_text(json.dumps({'error':str(exc),'solver':str(locals().get('cfg',{}).get('nedo_backend','GPU')),'frame_s':[]}),encoding='utf8')
            return 1
        finally:
            faulthandler.disable()

if __name__ == '__main__':
    if len(sys.argv) not in (4, 5):
        sys.exit('织岚仅支持单个布料模拟任务。')
    sys.exit(main(*sys.argv[1:]))
