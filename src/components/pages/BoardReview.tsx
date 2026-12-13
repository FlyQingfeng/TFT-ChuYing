import {useEffect, useRef, useState} from 'react';
import SearchIcon from '@mui/icons-material/Search';
import ReviewPicker from './ReviewPicker';
import {heroArt, iconById} from './reviewCatalog';
import styled from 'styled-components';
import {hextechButtonGhost, hextechButtonGold} from '../../styles/hextech';
import {forgeNames, type ForgeType, type NativeTestResult, type ReviewLabel, type ReviewReply} from '../../../src-backend/native-test/types';

const Panel = styled.dialog`
  color: #edf2fc;
  background: #142134;
  border: 1px solid #987647;
  margin: auto;
  padding: 18px;
  width: min(94vw, 560px);
  max-height: 93vh;
  overflow: auto;
  font-size: 13px;
  &::backdrop { background: #020812da; }
  h3 { color: #f0e6d2; margin-bottom: 12px; }
  section { display: flex; flex-wrap: wrap; gap: 14px; }
  aside { width: 166px; }
  aside img { width: 100%; display: block; margin-bottom: 8px; }
  fieldset { flex: 1; min-width: 205px; display: grid; gap: 8px; border: none; align-content: start; }
  label { display: flex; align-items: center; gap: 6px; }
  select { flex: 1; min-width: 0; width: 100%; padding: 5px; border: 1px solid #415069; background: #0d1727; color: #eef5ff; }
  p { margin: 10px 0; color: #adbed4; line-height: 1.6; }
  footer { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }
  button { ${hextechButtonGhost}; padding: 6px 10px; font-size: 12px; }
  button[type=submit] { ${hextechButtonGold}; }
  [role=alert] { color: #ff9aa9; }
`;

type Preview = Extract<ReviewReply, {preview: string}>;
interface Props {
    slot: string;
    result: NativeTestResult;
    close: () => void;
    saved: (reply: Exclude<ReviewReply, Preview>) => void;
}

const Choice = styled.button`
  && { flex: 1; justify-content: flex-start; min-width: 0; text-align: left; gap: 8px; }
  img { width: 24px; height: 24px; object-fit: cover; border-radius: 3px; }
  svg { margin-left: auto; font-size: 17px; color: #78d7fa; }
`;

export default function BoardReview({slot, result, close, saved}: Props) {
    const [picker,setPicker] = useState<number | 'hero' | null>(null);
    const frame = result.frame;
    const previous = result.labels?.[slot];
    const detection = result.detections.find(d => d.slot === slot);
    const cell = result.board[slot] ?? result.bench[slot];
    const [data, setData] = useState<Preview>();
    const [error, setError] = useState('');
    const [saving, setSaving] = useState(false);
    const dialog = useRef<HTMLDialogElement>(null);
    const [label, setLabel] = useState<ReviewLabel>(() => previous ?? {
        occupied: true, heroId: null, star: null, items: null, forgeType: cell?.forge?.type ?? null,
    });
    useEffect(() => {
        const el = dialog.current!;
        el.showModal();
        let active = true;
        window.nativeTest.review({action:'preview', frame, slot}).then(reply => {
            if (active && 'preview' in reply) setData(reply);
        }).catch(e => { if (active) setError(String(e)); });
        return () => { active = false; el.close(); };
    }, [slot,frame]);

    async function submit(remove = false) {
        setSaving(true);
        setError('');
        try {
            const reply = await window.nativeTest.review(remove ? {action:'remove',frame,slot} :
                {action:'save',frame,slot,label});
            if ('labels' in reply) saved(reply);
        } catch (e) {
            setError(String(e));
        } finally {
            setSaving(false);
        }
    }

    return <>
    <Panel ref={dialog} aria-label="棋子纠错" onCancel={e => { e.preventDefault(); if (!saving) close(); }}>
        <form onSubmit={e => {e.preventDefault(); void submit();}}>
            <h3>{slot.startsWith('SLOT_') ? '备战席纠错' : '棋子纠错'} · {slot}</h3>
            {data && <section>
                <aside>
                    <img src={data.preview} alt="原图局部"/>
                    <p>模型候选<br/>{cell?.forge ? cell.forge.name : <>{detection?.heroes[0]?.name ?? '未知英雄'} · {cell?.star?.value ?? '?'} 星<br/>
                        {cell?.equipment?.visibleCandidates?.map(item => item.name).join('、') || '未识别到装备'}</>}</p>
                </aside>
                <fieldset disabled={saving}>
                    <label>占位<select value={!label.occupied ? 'no' : label.forgeType ? 'forge' : 'yes'}
                        onChange={e => setLabel({...label,occupied:e.target.value !== 'no',
                            forgeType:e.target.value === 'forge' ? 'UNKNOWN' : null})}>
                        <option value="yes">有棋子</option>
                        {slot.startsWith('SLOT_') && <option value="forge">锻造器</option>}
                        <option value="no">确认空格</option>
                    </select></label>
                    {label.forgeType && <>
                        <label>种类<select value={label.forgeType}
                            onChange={e => setLabel({...label,forgeType:e.target.value as ForgeType})}>
                            <option value="UNKNOWN">类型未确认</option>
                            {Object.entries(forgeNames).filter(([key]) => key !== 'UNKNOWN').map(([key,name]) =>
                                <option key={key} value={key}>{name}</option>)}
                        </select></label>
                        <small>无法区分时保留「类型未确认」。锻造器不会用于英雄或星级训练。</small>
                    </>}
                    {label.occupied && !label.forgeType && <>
                        <label>英雄<Choice type="button" aria-label="选择英雄" onClick={() => setPicker('hero')}>
                            {label.heroId && <img alt="" src={heroArt(label.heroId,data.heroes[label.heroId]).portrait}/>}
                            {label.heroId ? data.heroes[label.heroId] : '搜索英雄或按费用选择'}<SearchIcon/>
                        </Choice></label>
                        <label>星级<select value={label.star ?? ''} onChange={e => setLabel({...label,star:Number(e.target.value) || null})}>
                            <option value="">未确认</option>{[1,2,3].map(n => <option key={n} value={n}>{n} 星</option>)}
                        </select></label>
                        {label.star && !data.hasBadge && <small>未定位血条，仅保存星级标签，不用于星标训练。</small>}
                        <label><input type="checkbox" checked={label.items !== null}
                            onChange={e => setLabel({...label,items:e.target.checked ? [] : null})}/>确认装备（全留空表示无装备）</label>
                        {label.items && [0,1,2].map(i => <label key={i}>装备 {i+1}
                            <Choice type="button" aria-label={`选择装备 ${i+1}`} disabled={i > label.items!.length} onClick={() => setPicker(i)}>
                                {label.items?.[i] && <img alt="" src={iconById.get(label.items[i])}/>}
                                {label.items?.[i] ? data.items[label.items[i]] : '搜索或按类别选择'}<SearchIcon/>
                            </Choice>
                        </label>)}
                    </>}
                </fieldset>
            </section>}
            <p>只填写能确认的字段。保存后自动导出原图、裁图与标签到本地训练集。</p>
            {error && <p role="alert">{error}</p>}
            <footer>
                {previous && <button type="button" disabled={saving} onClick={() => void submit(true)}>撤销标注</button>}
                <button type="button" disabled={saving} onClick={close}>取消</button>
                <button type="submit" disabled={!data || saving}>{saving ? '保存中…' : '保存并导出'}</button>
            </footer>
        </form>
    </Panel>
    {data && picker !== null && <ReviewPicker
        title={picker === 'hero' ? '英雄' : `装备 ${picker+1}`}
        hero={picker === 'hero'}
        current={picker === 'hero' ? label.heroId : label.items?.[picker]}
        values={picker === 'hero' ? data.heroes : data.items}
        suggestions={picker === 'hero' ? detection?.heroes.map(h => h.key) ?? [] :
            (cell?.equipment?.visibleCandidates ?? []).slice()
                .sort((a,b) => Number(b.position === picker+1) - Number(a.position === picker+1))
                .map(item => item.value ?? '')}
        close={() => setPicker(null)}
        choose={id => {
            if (picker === 'hero') setLabel({...label,heroId:id || null});
            else {
                const items = [...(label.items ?? [])];
                items[picker] = id;
                setLabel({...label,items:items.filter(Boolean)});
            }
            setPicker(null);
        }}
    />}
    </>;
}
