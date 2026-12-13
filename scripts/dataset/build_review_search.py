"""Regenerate offline phonetic search keys after changing the S19 catalog (pypinyin 0.55)."""
import json
from pathlib import Path
from pypinyin import lazy_pinyin

root = Path(__file__).resolve().parents[2]
catalog = json.loads((root/'native/vision/full-state/catalog.json').read_text('utf8'))
names = {entry['name'] for entry in catalog['champions'] + catalog['items']}
aliases = json.loads((root/'src/components/pages/reviewAliases.json').read_text('utf8'))
for values in aliases.values():
    names.update(values.split())
keys = {name:' '.join(lazy_pinyin(name.replace('·','').replace('/',''))) for name in sorted(names)}
keys.update({'薄暮法袍':'bo mu fa pao','光明版薄暮法袍':'guang ming ban bo mu fa pao'})
(root/'src/components/pages/reviewPinyin.json').write_text(json.dumps(keys,ensure_ascii=False,indent=2)+'\n','utf8')
