"""Arma web/index.html y web/sw.js. Uso: python3 build.py"""
import json, hashlib, os
t=open('template.html').read(); e=open('src/engine2.js').read(); L=json.load(open('web/log.json'))
c=L['config']; t=t.replace('__STEPS__',f"{c['steps']:,}").replace('__TOK__',f"{c['steps']*c['B']*c['T']/1e6:.1f}").replace('__MIN__',str(round(L.get('seconds',0)/60)))
t=t.replace('<script>\n{\nconst $=','<script>\n'+e+'</script>\n<script>\n{\nconst $=',1)
assert 'class Session' in t and '__' not in t
open('web/index.html','w').write(t)
files=['/','/index.html','/manifest.webmanifest','/model.json','/log.json']+['/fonts/'+f for f in sorted(os.listdir('web/fonts'))]+['/icons/'+f for f in sorted(os.listdir('web/icons'))]
h=hashlib.sha256()
for f in files[1:]: h.update(open('web'+f,'rb').read())
sw=open('sw.template.js').read().replace('__VERSION__',h.hexdigest()[:10]).replace('__FILES__',json.dumps(files,indent=2))
open('web/sw.js','w').write(sw); print('ok version',h.hexdigest()[:10],len(files),'archivos')
