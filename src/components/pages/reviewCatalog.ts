import {TEST_TFT_S19_CHESS} from '../../../public/TFTInfo/S19/chess';
import catalog from '../../../native/vision/full-state/catalog.json';
import aliases from './reviewAliases.json';
import syllables from './reviewPinyin.json';

const portraits = import.meta.glob<string>('../../assets/splash/s19/*.webp', {eager: true, import: 'default'});
const icons = import.meta.glob<string>('../../../public/resources/assets/images/equipment/*/*.{webp,jpg,png}',
    {eager: true, query: '?no-inline', import: 'default'});
export const iconById = new Map(Object.entries(icons).map(([path, url]) => [path.split('/').pop()!.split('.')[0], url]));
export const colors = ['#8295ab', '#a0adbf', '#42d99f', '#54a7ff', '#c282ff', '#ffcd62'];


const champions = new Map(catalog.champions.map(c => [c.id,c]));
const byKey = new Map(TEST_TFT_S19_CHESS.map(c => [c.hero_EN_name,c]));
const byName = new Map(TEST_TFT_S19_CHESS.map(c => [c.displayName,c]));
const groups: Record<string,string> = {
    component:'散件', core:'成装', artifact:'神器', emblem:'纹章', radiant:'光明', special:'特殊',
};
const equipment = new Map(catalog.items.map(i => [i.id,groups[i.path.split('/')[1].split('-')[0]]]));

export function heroArt(id?: string, name?: string) {
    const hero = id ? byKey.get(id) ?? byName.get(name ?? '') : undefined;
    return {
        portrait: hero && portraits[`../../assets/splash/s19/${hero.chessId}.webp`],
        cost: champions.get(id ?? '')?.cost ?? Number(hero?.price ?? 0),
    };
}

export function normalize(text: string) {
    return text.toLowerCase().replace(/[\s·/_.-]/g,'');
}

function tokens(name: string) {
    const parts = (syllables as Record<string,string>)[name]?.split(' ') ?? [];
    return [name,parts.join(''),parts.map(p => p[0]).join('')].map(normalize).filter(Boolean);
}

export function catalogEntry(id: string, name: string, hero: boolean) {
    const art = heroArt(id,name);
    const category = hero ? (art.cost ? `${art.cost}费` : '其他') : equipment.get(id) ?? '特殊';
    const shortNames = (aliases as Record<string,string>)[name.replace(/^(光明版|棱彩版)/,'')]?.split(' ') ?? [];
    const keys = [...tokens(name), ...shortNames.flatMap(tokens)];
    if (category === '光明') {
        keys.push(...shortNames.flatMap(alias => [`光明${alias}`,`光明版${alias}`]));
    }
    return {id,name,category,keys,icon:hero ? art.portrait : iconById.get(id),cost:hero ? art.cost : 0};
}

export type CatalogEntry = ReturnType<typeof catalogEntry>;
export const itemGroups = Object.values(groups);
