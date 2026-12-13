import {useEffect, useMemo, useRef, useState} from 'react';
import styled from 'styled-components';
import {catalogEntry, colors, itemGroups, normalize, type CatalogEntry} from './reviewCatalog';

const Picker = styled.dialog`
  margin: auto;
  width: min(94vw, 760px);
  height: min(91vh, 620px);
  padding: 16px;
  border: 1px solid #876d43;
  background: #131f30;
  color: #f0e6d2;
  border-radius: 6px;
  font-size: 13px;
  &[open] { display: flex; flex-direction: column; gap: 10px; }
  &::backdrop { background: #030913b0; }
  header, nav { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  header strong { margin-right: auto; font-size: 16px; }
  button, input { font: inherit; color: inherit; background: #1e3046; border: 1px solid #35485e; border-radius: 4px; padding: 5px 10px; }
  button { cursor: pointer; }
  button:hover, button:focus-visible, button[aria-pressed=true] { color: #82e3ff; border-color: #56bfe6; background: #1e3a51; }
  input { background: #0c1725; padding: 10px; outline: none; }
  input:focus { border-color: #62c6f4; }
  small { color: #acbdd1; font-size: 12px; }
  section { display: grid; grid-template-columns: repeat(auto-fill,minmax(126px,1fr)); align-content: start; gap: 6px; overflow: auto; flex: 1; }
  section button { display: flex; text-align: left; gap: 7px; align-items: center; padding: 6px; min-height: 56px; }
  section button[data-active=true] { border-color: #ffd489; background: #354059; }
  section button:focus-visible { outline: 2px solid #82e3ff; outline-offset: -2px; }
  section span { overflow-wrap: anywhere; font-size: 12px; }
  section small { display: block; margin-top: 3px; font-size: 11px; }
  img { width: 36px; height: 36px; flex-shrink: 0; border: 1px solid #607893; border-radius: 4px; object-fit: cover; }
`;

interface Props {
    title: string;
    hero: boolean;
    values: Record<string,string>;
    suggestions: string[];
    current?: string | null;
    close: () => void;
    choose: (id: string) => void;
}

export default function ReviewPicker({title,hero,values,suggestions,current,close,choose}: Props) {
    const dialog = useRef<HTMLDialogElement>(null);
    const grid = useRef<HTMLElement>(null);
    const [query,setQuery] = useState('');
    const [category,setCategory] = useState('');
    const [active,setActive] = useState(0);
    const entries = useMemo(() => Object.entries(values).map(([id,name]) => catalogEntry(id,name,hero)),[values,hero]);
    const groups = hero ? [...new Set(entries.map(e => e.category))].sort((a,b) => a.localeCompare(b,'zh-CN')) : itemGroups;
    const term = normalize(query);
    function rank(entry: CatalogEntry) {
        const index = suggestions.indexOf(entry.id);
        if (!term) return index < 0 ? 10 : index;
        if (normalize(entry.name) === term) return -30;
        const variant = entry.category === '光明' ? 1 : 0;
        if (entry.keys.includes(term)) return -20 + variant;
        if (entry.keys.some(k => k.startsWith(term))) return -10 + variant;
        return variant;
    }
    const results = entries.filter(e => (!category || category === e.category) && e.keys.some(k => k.includes(term)))
        .sort((a,b) => rank(a)-rank(b) || a.cost-b.cost || groups.indexOf(a.category)-groups.indexOf(b.category) || a.name.localeCompare(b.name,'zh-CN'));
    useEffect(() => {
        const el = dialog.current!;
        el.showModal();
        el.querySelector('input')?.focus();
        return () => el.close();
    },[]);
    useEffect(() => {
        if (grid.current) grid.current.scrollTop = 0;
    },[query,category]);
    useEffect(() => {
        grid.current?.children[active]?.scrollIntoView({block:'nearest'});
    },[active]);
    return <Picker ref={dialog} aria-label={`选择${title}`} onCancel={e => { e.preventDefault(); close(); }}>
        <header>
            <strong>选择{title}</strong>
            {current && <button type="button" onClick={() => choose('')}>清除选择</button>}
            <button type="button" onClick={close}>返回</button>
        </header>
        <input type="search" aria-label={`搜索${title}`} value={query} placeholder={hero ?
            '输入英雄名、拼音、首字母或别名，如 艾希 / ax / 寒冰' : '输入装备名、拼音、首字母或别名，如 羊刀 / qld / 法爆'}
            onChange={e => {setQuery(e.target.value); setActive(0);}}
            onKeyDown={e => {
                if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                if (e.key === 'Enter') {
                    e.preventDefault();
                    if (results[active]) choose(results[active].id);
                } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    e.preventDefault();
                    setActive(i => Math.max(0,Math.min(results.length-1,i+(e.key === 'ArrowDown' ? 1 : -1))));
                } else if (e.key === 'Escape') {
                    e.preventDefault();
                    close();
                }
            }}/>
        <nav>{['',...groups].map(group => <button type="button" key={group} aria-pressed={category === group}
            onClick={() => {setCategory(group); setActive(0); dialog.current?.querySelector('input')?.focus();}}>{group || '全部'}</button>)}</nav>
        <small role="status">{results.length} 项 · ↑ ↓ 切换 · Enter 选择 · Esc 返回</small>
        <section ref={grid}>
            {results.map((entry,i) => <button type="button" key={entry.id} data-active={i === active} aria-pressed={entry.id === current}
                onClick={() => choose(entry.id)}>
                {entry.icon && <img src={entry.icon} alt="" style={{borderColor:hero ? colors[entry.cost] : undefined}}/>}
                <span>{entry.name}<small>{entry.category}{suggestions.includes(entry.id) && ' · 候选'}{entry.id === current && ' ✓'}</small></span>
            </button>)}
        </section>
        {!results.length && <header>没有匹配项<button type="button" onClick={() => {
            setQuery(''); setCategory(''); setActive(0); dialog.current?.querySelector('input')?.focus();
        }}>清空筛选</button></header>}
    </Picker>;
}
