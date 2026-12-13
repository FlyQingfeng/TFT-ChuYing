import {execFile, type ChildProcess} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {mkdir} from 'node:fs/promises';
import {delimiter, join} from 'node:path';
import {shell} from 'electron';
import type {TrainingAction, TrainingReport, TrainingState} from '../src-backend/native-test/types';

interface Versions {active: string; previous?: string; latest?: string}

export function createTrainer(root: string, resetWorker: () => void) {
    const folder = join(root,'dataset-export','board-review');
    const index = join(folder,'index.jsonl');
    const runs = join(root,'dataset-export','review-model','runs');
    const config = join(runs,'versions.json');
    const script = join(root,'native','vision','board','train_review.py');
    const deps = join(root,'native','vision','.local','review-deps');
    const initial = process.env.TFT_BASELINE === '1' ? '原版' : process.env.TFT_REVIEW_MODEL ? '外部模型' : '内置模型';
    const read = (file: string) => JSON.parse(readFileSync(file,'utf8'));
    let versions: Versions = {active:initial};
    let error = '';
    let stage = '';
    let job: ChildProcess | undefined;

    function directory(id: string) {
        if (!/^\d{13}$/.test(id)) throw new Error('训练版本号无效');
        return join(runs,id);
    }

    function verify(id: string): TrainingReport {
        const path = directory(id);
        for (const file of ['heroes.onnx','heroes.labels.json','stars.npz','metrics.json']) {
            if (!existsSync(join(path,file))) throw new Error('模型文件不完整，请重新训练');
        }
        return read(join(path,'metrics.json'));
    }

    if (existsSync(config)) {
        try {
            const saved: Versions = read(config);
            if (saved.active !== initial) verify(saved.active);
            versions = saved;
        } catch (e) {
            error = '读取本地版本失败，已恢复默认模型。' + String(e);
        }
    }

    function persist(next: Versions) {
        writeFileSync(config+'.tmp',JSON.stringify(next,null,2));
        renameSync(config+'.tmp',config);
        versions = next;
    }

    function environment() {
        if (versions.active === initial) return process.env;
        return {...process.env,TFT_REVIEW_MODEL:directory(versions.active),TFT_BASELINE:'0'};
    }

    function status(): TrainingState {
        const text = existsSync(index) ? readFileSync(index,'utf8') : '';
        const rows = text.split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
        const valid = rows.filter(r => r.split === 'train' && r.occupied && !r.forgeType);
        let report: TrainingReport | undefined;
        if (versions.latest) {
            try { report = verify(versions.latest); } catch (e) { error = String(e); }
        }
        return {
            folder,frames:new Set(rows.map(r => r.frame)).size,labels:rows.length,
            heroes:valid.filter(r => r.heroId).length,
            stars:valid.filter(r => r.star && r.badge).length,
            missingBadge:valid.filter(r => r.star && !r.badge).length,
            running:!!job,stage,error,active:versions.active,latest:versions.latest,previous:versions.previous,report,
            changed:report?.indexHash !== createHash('sha256').update(text).digest('hex'),
        };
    }

    function start() {
        const id = String(Date.now());
        const out = directory(id);
        const env = {...environment(),OPENBLAS_NUM_THREADS:'3',
            PYTHONPATH:[deps,process.env.PYTHONPATH].filter(Boolean).join(delimiter)};
        stage = '正在启动训练';
        error = '';
        job = execFile(process.env.PYTHON || 'python',['-X','utf8','-B',script,'--bundle','--out',out],
            {cwd:root,env,windowsHide:true,timeout:30*60*1000,encoding:'utf8'}, (failure,_stdout,stderr) => {
                job = undefined;
                stage = '';
                if (failure) {
                    error = stderr.includes('No module named') ? '训练依赖缺失，请安装 native/vision/board/requirements.txt。'+stderr.trim().split('\n').pop()
                        : (stderr.trim() || failure.message).slice(-600);
                    return;
                }
                try {
                    verify(id);
                    persist({...versions,latest:id});
                } catch (e) { error = String(e); }
            });
        job.stdout?.setEncoding('utf8').on('data',(chunk: string) => {
            for (const line of chunk.split(/\r?\n/)) if (line.startsWith('STAGE ')) stage = line.slice(6);
        });
    }

    async function handle(action: TrainingAction): Promise<TrainingState> {
        if (action === 'open') {
            await mkdir(folder,{recursive:true});
            const reason = await shell.openPath(folder);
            if (reason) throw new Error(reason);
        } else if (action === 'start') {
            await mkdir(runs,{recursive:true});
            if (job) throw new Error('正在训练，请勿重复启动');
            const state = status();
            if (!state.heroes && !state.stars && !versions.latest) throw new Error('请先确认英雄或带星标的星级');
            start();
        } else if (action === 'apply' || action === 'rollback') {
            if (job) throw new Error('请等待训练结束');
            const target = action === 'apply' ? versions.latest : versions.previous;
            if (!target || target === versions.active) throw new Error('没有可切换的版本');
            if (action === 'apply' && status().changed) throw new Error('标注已改变，请重新训练');
            if (target !== initial) verify(target);
            resetWorker();
            persist({...versions,active:target,previous:versions.active});
            error = '';
        }
        return status();
    }
    return {handle,environment,close:() => job?.kill()};
}
