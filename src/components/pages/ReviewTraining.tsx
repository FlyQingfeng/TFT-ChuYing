import {useEffect, useRef, useState} from 'react';
import {LinearProgress} from '@mui/material';
import styled from 'styled-components';
import type {TrainingAction, TrainingState} from '../../../src-backend/native-test/types';
import {hextechButtonGhost, hextechButtonGold} from '../../styles/hextech';

const Panel = styled.dialog`
  width: min(94vw, 610px);
  max-height: 93vh;
  overflow: auto;
  margin: auto;
  padding: 18px;
  background: #142134;
  border: 1px solid #907241;
  border-radius: 6px;
  color: #edf2fc;
  font-size: 13px;
  &::backdrop { background: #030913bb; }
  header, footer { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  footer { justify-content: flex-end; margin-top: 14px; }
  h3 { font-size: 16px; color: #f0e6d2; margin-right: auto; }
  p { margin: 10px 0; color: #b9c9df; line-height: 1.65; overflow-wrap: anywhere; user-select: text; }
  section { margin: 12px 0; border: 1px solid #34465e; padding: 10px; background: #101c2c; }
  section p:last-child { margin-bottom: 0; }
  strong { color: #ffdb91; }
  [role=alert] { color: #ffad92; }
  article { margin: 12px 0; display: grid; grid-template-columns: repeat(4,1fr); gap: 7px; }
  article span { padding: 8px; background: #20324a; border-radius: 4px; color: #bfcee4; }
  b { display: block; color: #84deff; font-size: 19px; }
  button { ${hextechButtonGhost}; font-size: 12px; padding: 6px 10px; }
  button.primary { ${hextechButtonGold}; font-size: 12px; padding: 6px 10px; }
`;

function version(id: string) {
    return /^\d{13}$/.test(id) ? new Date(Number(id)).toLocaleString('zh-CN',{hour12:false}) : id;
}

export default function ReviewTraining({close, switched}: {close: () => void; switched: () => void}) {
    const dialog = useRef<HTMLDialogElement>(null);
    const [state,setState] = useState<TrainingState>();
    const [pending,setPending] = useState(false);
    const [error,setError] = useState('');
    useEffect(() => {
        const el = dialog.current!;
        el.showModal();
        return () => el.close();
    },[]);
    useEffect(() => {
        let active = true;
        let timer: ReturnType<typeof setTimeout>;
        async function poll() {
            try {
                const next = await window.nativeTest.training('status');
                if (!active) return;
                setState(next);
                if (next.running) timer = setTimeout(poll,600);
            } catch (e) { if (active) setError(String(e)); }
        }
        void poll();
        return () => {active = false; clearTimeout(timer);};
    },[state?.running]);

    async function act(action: TrainingAction) {
        setPending(true);
        setError('');
        try {
            const next = await window.nativeTest.training(action);
            setState(next);
            if (action === 'apply' || action === 'rollback') switched();
        } catch (e) {
            setError(String(e));
        } finally { setPending(false); }
    }

    const report = state?.report;
    const locked = pending || state?.running;
    return <Panel ref={dialog} aria-label="重新训练" onCancel={e => {e.preventDefault(); if (!pending) close();}}>
        <header>
            <h3>重新训练 · 原生识别测试</h3>
            <button disabled={pending} onClick={() => void act('open')}>打开纠错目录</button>
        </header>
        {state && <>
            <p>{state.folder}</p>
            <article>
                <span>截图<b>{state.frames}</b></span>
                <span>标注格<b>{state.labels}</b></span>
                <span>英雄样本<b>{state.heroes}</b></span>
                <span>星标裁图<b>{state.stars}</b></span>
            </article>
            <p>使用原训练集和已确认的纠错样本，更新英雄分类层与星级分类器。
                {state.missingBadge > 0 && `有 ${state.missingBadge} 条星级标注缺少星标裁图，暂不参与星级训练。`}
                装备和占位仅保存标注，锻造器参考图自动生效。</p>
            <div>当前版本 <strong>{version(state.active)}</strong></div>
            {state.running ? <section role="status">
                <p>{state.stage}…</p>
                <LinearProgress/>
                <p>可关闭弹窗继续使用，训练期间请保留应用运行，暂勿修改标注。</p>
            </section> : report && state.latest ? <section>
                <strong>最近训练 · {version(state.latest)}{state.latest === state.active && ' · 使用中'}</strong>
                <p>共 {report.classes} 类英雄，{report.train} 张训练图，含 {report.manualHeroes} 张纠错图。星级使用 {report.manualStars} 张纠错裁图。</p>
                <p>英雄留出集命中 训练前 {report.currentTest}/{report.test} → 新版 {report.candidateTest}/{report.test}
                    （{(100*report.candidateTest/report.test).toFixed(2)}%）</p>
                {report.candidateTest < report.currentTest && <p role="alert">新模型命中数下降，建议保留当前版本。</p>}
                {state.changed && <p>标注已更新，请重新训练后再启用。</p>}
            </section> : <p>训练结果会另存为新版本，启用后才会影响测试页。</p>}
        </>}
        {(error || state?.error) && <p role="alert">{error || state?.error}</p>}
        <footer>
            <button disabled={pending} onClick={close}>关闭</button>
            {state?.previous && <button title={version(state.previous)} disabled={locked}
                onClick={() => void act('rollback')}>切回上一版</button>}
            <button className="primary" disabled={!state || locked || (!state.heroes && !state.stars && !state.latest)}
                onClick={() => void act('start')}>{state?.running ? '训练中…' : '开始训练'}</button>
            {report && state?.latest !== state?.active && <button disabled={locked || state?.changed}
                onClick={() => void act('apply')}>启用新模型</button>}
        </footer>
    </Panel>;
}
