"""Summarize verified within-asset pairs and assemble real terminal images."""
import csv
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
raw=root/'raw'
validation=json.loads((root/'validation.json').read_text(encoding='utf-8'))
assert validation['status']=='PASS' and not validation['partial_validation']
rows=json.loads((raw/'panel/episodes.json').read_text())
output=root/'figures';output.mkdir(exist_ok=True)
records=[];summaries={}
for aid in ['G01','A08']:
    subset=[r for r in rows if r['asset']==aid]
    pairs=[r for r in validation['paired_outcomes'] if r['asset']==aid]
    summaries[aid]={'pairs':len(pairs),'native_successes':sum(r['native'] for r in pairs),'GS_successes':sum(r['gs'] for r in pairs),
                    'both_success':sum(r['native'] and r['gs'] for r in pairs),'native_only':sum(r['native'] and not r['gs'] for r in pairs),
                    'GS_only':sum(not r['native'] and r['gs'] for r in pairs),'both_fail':sum(not r['native'] and not r['gs'] for r in pairs)}
    for r in subset:records.append({'asset':aid,'state_id':r['state_id'],'arm':r['arm'],'success':int(r['success']),
                                   'policy_controls':r['policy_controls'],'exit_reason':r['exit_reason'],'video_frames':r['video_frames'],
                                   'wall_seconds':r['elapsed_seconds'],'shared_state_sha256':r['initial_complete_state_sha256']})
with (output/'episodes.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(sorted(records,key=lambda r:(r['asset'],r['state_id'],r['arm'])))
(root/'analysis.json').write_text(json.dumps({'status':'PASS','assets':summaries,'scope':'One CPU task, five developmental initial states per asset; paired observation intervention, original predicates and horizon.'},indent=2)+'\n',encoding='utf-8')
panel=256;gap=16;left=28;top=86;row_height=304
canvas=Image.new('RGB',(4*(panel+gap)+left*2-gap,5*row_height+top+44),'white')
draw=ImageDraw.Draw(canvas);font=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',18);small=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',15)
draw.text((left,15),'Actual post-action terminal frames; each arm shown at its own official termination',font=font,fill='#12334d')
columns=[('G01','native'),('G01','gs'),('A08','native'),('A08','gs')]
for j,(aid,arm) in enumerate(columns):draw.text((left+j*(panel+gap),51),aid+' / '+arm,font=font,fill='#12334d')
for i,state in enumerate(range(15,20)):
    for j,(aid,arm) in enumerate(columns):
        r=next(r for r in rows if r['asset']==aid and r['arm']==arm and r['state_id']==state)
        x=left+j*(panel+gap);y=top+i*row_height
        with Image.open(raw/'panel'/f'{aid}_i{state:02d}'/arm/'terminal.png') as image:canvas.paste(image.convert('RGB'),(x,y))
        draw.text((x,y+264),f"state{state}: {'SUCCESS' if r['success'] else 'HORIZON'} / {r['policy_controls']} controls",font=small,fill='#12334d')
draw.text((left,canvas.height-30),'Official instantaneous task labels; source PNGs are post-action captures. Frozen video holds add no physics.',font=small,fill='#12334d')
canvas.save(output/'terminal-contact-sheet.png')
print(json.dumps({'status':'PASS','assets':summaries,'terminal_images':20}))
