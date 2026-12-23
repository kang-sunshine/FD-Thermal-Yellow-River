from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from pathlib import Path, PurePosixPath
import zipfile,hashlib,json,csv,re,shutil,datetime
OUT=Path(__file__).resolve().parents[1]; ROOT=OUT.parents[1]
def save(rows,name):
 if hasattr(rows,'to_dict'):rows=rows.to_dict('records')
 p=OUT/name
 p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 rows=[]; inventories=[]
 archives=sorted(_fd_config.local_path('raster_archive_directory').glob('*.zip'))
 for p in archives:
  print('RECEIVE',p.name,flush=True)
  cached=OUT/'receipt_chunks'/f'{p.name}.json';cached.parent.mkdir(exist_ok=True)
  if cached.exists():
   d=json.loads(cached.read_text());rows.extend(d['members']);inventories.append(d['archive']);continue
  ar=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p),status='PASS',free_bytes=shutil.disk_usage(ROOT).free)
  mem=[]
  try:
   with zipfile.ZipFile(p) as z:
    ar.update(members=len(z.infolist()),uncompressed_bytes=sum(i.file_size for i in z.infolist()))
    for i in z.infolist():
     if i.is_dir():continue
     n=PurePosixPath(i.filename.replace('\\','/'))
     if n.is_absolute() or '..' in n.parts or ':' in str(n):raise ValueError('Unsafe ZIP member '+str(n))
     dest=OUT/'staging'/p.stem/Path(*n.parts);dest.parent.mkdir(parents=True,exist_ok=True)
     if shutil.disk_usage(ROOT).free<i.file_size+(8<<30):raise ValueError('Insufficient space reserve')
     h=hashlib.sha256()
     tmp=dest.with_name(dest.name+'.partial')
     with z.open(i) as src,tmp.open('wb') as dst:
      for b in iter(lambda:src.read(8<<20),b''):h.update(b);dst.write(b)
     digest=h.hexdigest()
     if dest.exists():
      if sha(dest)!=digest:raise ValueError('Existing staging conflict')
      tmp.unlink()
     else:tmp.rename(dest)
     mem.append(dict(archive=str(p),member=i.filename,path=str(dest),bytes=i.file_size,crc32=f'{i.CRC:08x}',crc_status='PASS',sha256=digest,extension=dest.suffix,signature=dest.open('rb').read(4).hex()))
  except Exception as e:ar.update(status='FAIL',error=str(e))
  cached.write_text(json.dumps(dict(archive=ar,members=mem),ensure_ascii=False,indent=2),encoding='utf-8')
  rows.extend(mem);inventories.append(ar);save(inventories,'V47_NEW_ZIP_INVENTORY.csv');save(rows,'V47_ZIP_MEMBERS.csv')
 save(inventories,'V47_NEW_ZIP_INVENTORY.csv');save(rows,'V47_ZIP_MEMBERS.csv')
 print('RECEIPT_COMPLETE',len(inventories),len(rows),flush=True)
if __name__=='__main__':main()
