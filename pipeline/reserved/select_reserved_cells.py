"""Reserved-cell selection excerpt from the original research program."""
from pathlib import Path
import argparse
import random
import math
import pandas as pd


def select(all_sites, previous_development, output_dir):
 allsites=pd.read_csv(all_sites)
 old=pd.read_csv(previous_development)
 ROOT=Path(output_dir)
 ROOT.mkdir(parents=True,exist_ok=True)
 oldids=set(old.site_id)
 assert len(allsites)==96 and len(old)==12 and allsites.site_id.nunique()==96
 candidate=allsites.loc[~allsites.site_id.isin(oldids)].copy().sort_values(['lon','lat']).reset_index(drop=True)
 assert len(candidate)==84
 coords_old=[(float(r.lon),float(r.lat)) for r in old.itertuples()]
 def approxkm(a,b):
  return 111.195 * math.hypot((a[0]-b[0])*math.cos(math.radians((a[1]+b[1])/2)),a[1]-b[1])
 random.seed(20261022)
 # outcome-blind longitude-stratified selection; use fixed random ordering per quartile.
 candidate['lon_bin']=pd.qcut(candidate['lon'].rank(method='first'),4,labels=['W','CW','CE','E'])
 dev=[]; blind=[]
 for label,sub in candidate.groupby('lon_bin',observed=True):
  opts=sub.to_dict('records'); random.shuffle(opts)
  dev.extend(opts[:3]);
  # independent holdout prioritizes spatial distance to ALL previously chosen development locations and previous holdouts.
  rest=opts[3:]
  for k in range(3):
   forbidden=coords_old+[(float(x['lon']),float(x['lat'])) for x in dev+blind]
   pick=max(rest,key=lambda x:(min(approxkm((float(x['lon']),float(x['lat'])),p) for p in forbidden),-opts.index(x)))
   blind.append(pick);rest.remove(pick)
 cols=['site_id','grid_x','grid_y','lon','lat','sampling_seed','lon_bin']
 for label,data in [('DEV12',dev),('BLIND12',blind)]:
  df=pd.DataFrame(data)[cols].copy();df.insert(0,'group',label)
  df.to_csv(ROOT/('FD_V34_'+label+'_FROZEN_SITES.csv'),index=False)
 old_df=allsites.loc[allsites.site_id.isin(oldids),[c for c in cols if c!='lon_bin']].copy(); old_df['lon_bin']='LEGACY'; old_df=old_df[cols]; old_df.insert(0,'group','EXISTING12');old_df.to_csv(ROOT/'FD_V34_EXISTING12_FROZEN_SITES.csv',index=False)
 entire=pd.concat([old_df,pd.DataFrame(dev).assign(group='DEV12')[['group']+cols],pd.DataFrame(blind).assign(group='BLIND12')[['group']+cols]])
 assert len(entire)==36 and entire.site_id.nunique()==36
 entire.to_csv(ROOT/'FD_V34_GROUPS_36_FROZEN.csv',index=False)
 print('group counts',entire.group.value_counts().to_dict())
 def summary(data,excluded):
  return {'min_distance_from_non_holdout_km':min(min(approxkm((float(r['lon']),float(r['lat'])),(float(x['lon']),float(x['lat']))) for x in excluded) for r in data),'ids':[x['site_id'] for x in data]}
 print('BLIND minimum km from 24 develop+old:',summary(blind, list(old.to_dict('records'))+dev)['min_distance_from_non_holdout_km'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-sites", required=True, type=Path)
    parser.add_argument("--previous-development", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args=parser.parse_args()
    select(args.all_sites,args.previous_development,args.output_dir)


if __name__ == "__main__":
    main()
