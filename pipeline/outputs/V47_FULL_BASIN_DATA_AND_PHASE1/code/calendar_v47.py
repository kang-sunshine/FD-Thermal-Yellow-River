from audit_v47 import *
def run():
 m=pd.read_csv(OUT/'V47_ALL_DATASET_MANIFEST.csv');rows=[]
 for r in m[m['product'].isin(['LST_WINTER','LST_2025_BUFFER'])&~m.duplicate_of.fillna('').astype(bool)].to_dict('records'):
  with rasterio.open(r['path']) as d:b=parse(d,L,r['product'],int(r['year']))
  y=int(r['year']);expected=pd.date_range(f'{y}-01-01',f'{y}-02-28' if y==2025 else f'{y}-12-31')
  for s in ['TERRA','AQUA']:
   actual=set(b[b.source.eq(s)].source_date)
   for dt in expected:
    if y<2025 and dt.month in range(3,11):continue
    if s=='AQUA' and dt<pd.Timestamp('2002-07-04'):continue
    if dt.strftime('%Y-%m-%d') not in actual:rows.append(dict(year=y,source=s,source_date=dt.strftime('%Y-%m-%d')))
 print('WINTER_MISSING',rows,flush=True);save(rows,'V47_WINTER_CALENDAR_PREFLIGHT.csv')
if __name__=='__main__':run()
