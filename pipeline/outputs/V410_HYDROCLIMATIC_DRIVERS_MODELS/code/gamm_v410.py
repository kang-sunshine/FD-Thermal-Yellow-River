from common_v410 import *
from scipy.linalg import cho_factor,cho_solve,cholesky,solve_triangular
from scipy.optimize import minimize,check_grad
from sklearn.preprocessing import SplineTransformer
from scipy.stats import norm
import joblib
VARS=['pre_RootSM_32','pre_vpd_hourly_mean_kPa_32','pre_swdown_Wm2_32','pre_tmax_C_32','pre_precip_mm_32']
LC=['lc_prior_forest_fraction','lc_prior_grass_fraction','lc_prior_crop_mosaic_fraction','lc_prior_shrub_fraction']
class Design:
 def __init__(self,q):
  self.med={c:float(q[c].median()) for c in VARS+LC+['lon','lat']};self.scale={c:float(q[c].std() or 1) for c in VARS+LC+['lon','lat']};self.spl={};self.center={};self.white={};self.pairs=[(VARS[0],VARS[1]),(VARS[0],VARS[2])];self.icenter={};self.iwhite={};self.groups={};self.levels={c:sorted(q[c].unique()) for c in ['event_year','block_200km']}
  for c in VARS:
   x=q[[c]].fillna(self.med[c]);s=SplineTransformer(n_knots=5,degree=3,knots='quantile',include_bias=False).fit(x);b=s.transform(x);self.spl[c]=s;self.center[c]=b.mean(axis=0);k=b.shape[1];pen=np.diff(np.eye(k),n=2,axis=0);pen=pen.T@pen+.1*np.eye(k);self.white[c]=solve_triangular(cholesky(pen,lower=True).T,np.eye(k),lower=False)
  for a,b in self.pairs:
   ba=self.base(q,a);bb=self.base(q,b);raw=np.einsum('ij,ik->ijk',ba,bb).reshape(len(q),-1);self.icenter[(a,b)]=raw.mean(axis=0);k=ba.shape[1];diff=np.diff(np.eye(k),n=2,axis=0);pen=diff.T@diff+.1*np.eye(k);p=np.kron(pen,np.eye(k))+np.kron(np.eye(k),pen);self.iwhite[(a,b)]=solve_triangular(cholesky(p,lower=True).T,np.eye(k*k),lower=False)
  self.matrix(q)
 def base(self,q,c):return self.spl[c].transform(q[[c]].fillna(self.med[c]))-self.center[c]
 def matrix(self,q):
  def std(c):return ((q[c].fillna(self.med[c])-self.med[c])/self.scale[c]).to_numpy()
  fixed=[np.ones(len(q)),q.season_sin.to_numpy(),q.season_cos.to_numpy(),std('lon'),std('lat')]+[std(c) for c in LC]+[std(VARS[0])*std(c) for c in LC];self.fixed_names=['intercept','season_sin','season_cos','lon','lat']+LC+['RootSM_x_'+c for c in LC];parts=[np.column_stack(fixed)];p=parts[0].shape[1];self.nfixed=p;self.groups={}
  for c in VARS:
   b=self.base(q,c)@self.white[c];parts.append(b);self.groups['smooth_'+c]=np.arange(p,p+b.shape[1]);p+=b.shape[1]
  for a,b in self.pairs:
   raw=np.einsum('ij,ik->ijk',self.base(q,a),self.base(q,b)).reshape(len(q),-1);v=(raw-self.icenter[(a,b)])@self.iwhite[(a,b)];parts.append(v);self.groups['tensor_'+a+'_X_'+b]=np.arange(p,p+v.shape[1]);p+=v.shape[1]
  for c in ['event_year','block_200km']:
   v=(q[c].to_numpy()[:,None]==np.asarray(self.levels[c])[None,:]).astype(float);parts.append(v);self.groups['random_'+c]=np.arange(p,p+v.shape[1]);p+=v.shape[1]
  return np.column_stack(parts)
def fit(q,end):
 y=q['target_'+end].to_numpy();design=Design(q);C=design.matrix(q);ctc=C.T@C;cty=C.T@y;yty=float(y@y);n,p=C.shape;df=n-design.nfixed;groups=design.groups;glist=list(groups);last={}
 def solve(t,gradient=True):
  pen=np.zeros(p)
  for name,l in zip(glist,np.exp(t)):pen[groups[name]]=l
  m=ctc+np.diag(pen);cf=cho_factor(m,lower=True,check_finite=False);beta=cho_solve(cf,cty,check_finite=False);inv=cho_solve(cf,np.eye(p),check_finite=False);Q=float(yty-cty@beta);val=df*np.log(Q/df)+2*np.log(np.diag(cf[0])).sum()-sum(len(groups[name])*x for name,x in zip(glist,t));grad=np.array([df/Q*np.exp(x)*np.square(beta[groups[name]]).sum()+np.exp(x)*np.diag(inv)[groups[name]].sum()-len(groups[name]) for name,x in zip(glist,t)]);last.update(beta=beta,inv=inv,Q=Q,pen=pen);return val,grad
 graderr=check_grad(lambda t:solve(t)[0],lambda t:solve(t)[1],np.full(len(groups),2.),epsilon=1e-4);res=minimize(solve,np.full(len(groups),2.),jac=True,method='L-BFGS-B',bounds=[(-10,18)]*len(groups),options={'maxiter':350,'ftol':1e-12,'gtol':1e-5,'maxls':40});solve(res.x);beta=last['beta'];inv=last['inv'];sigma2=last['Q']/df;resid=y-C@beta;meat=np.zeros((p,p));G=q.block_200km.nunique()
 for b in q.block_200km.unique():
  mask=q.block_200km.eq(b).to_numpy();u=C[mask].T@resid[mask];meat+=np.outer(u,u)
 sandwich=inv@meat@inv*G/(G-1);posterior=sigma2*inv;edfmat=inv@ctc;rows=[]
 for name,x in zip(glist,res.x):rows.append(dict(endpoint=end,term=name,model_type='Gaussian penalized spline GAMM; marginal REML; year and 200km block Gaussian random intercepts',n_events=n,n_sites=q.site_id.nunique(),n_blocks=G,coefficients=p,term_coefficients=len(groups[name]),EDF=float(np.diag(edfmat)[groups[name]].sum()),lambda_penalty=float(np.exp(x)),variance_component=float(sigma2/np.exp(x)),converged=bool(res.success),optimizer_message=str(res.message),iterations=res.nit,gradient_max=float(np.abs(res.jac).max()),gradient_finite_difference_error=graderr,residual_sd=np.sqrt(sigma2),in_sample_R2=1-np.square(resid).sum()/np.square(y-y.mean()).sum(),CI='pointwise 200km block sandwich conditional on fitted smoothing; not causal'))
 for j,c in enumerate(design.fixed_names):
  se=float(np.sqrt(max(0,sandwich[j,j])));rows.append(dict(endpoint=end,term='fixed_'+c,estimate=beta[j],SE_block=se,CI_low=beta[j]-1.96*se,CI_high=beta[j]+1.96*se,converged=bool(res.success),model_type='same GAMM fixed term',n_events=n))
 # Curves include conditional tensor and LC contributions, with year/block population effects set to zero.
 reference={c:q[c].median() for c in VARS+LC+['lon','lat','season_sin','season_cos']};reference.update(event_year=-999,block_200km='NO_RANDOM_LEVEL');ref=pd.DataFrame([reference]);r=design.matrix(ref)[0];curves=[];surfaces=[]
 def contrast(mat):
  est=mat@beta;se=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',mat,sandwich,mat)));return est,se
 nonlinear=[]
 for c in VARS:
  grid=np.linspace(q[c].quantile(.05),q[c].quantile(.95),50);tt=pd.DataFrame([reference]*len(grid));tt[c]=grid;dm=design.matrix(tt)-r;est,se=contrast(dm)
  for x,e,s in zip(grid,est,se):curves.append(dict(endpoint=end,variable=c,x=x,reference=reference[c],effect_C=e,CI_low=e-1.96*s,CI_high=e+1.96*s,CI_method='200km block sandwich conditional smoothing; pointwise',support_min=q[c].quantile(.05),support_max=q[c].quantile(.95),interpretation='conditional association; year and block random effects zero'))
  lo=q[c].quantile(.1);hi=q[c].quantile(.9);mid=(lo+hi)/2;tt=pd.DataFrame([reference]*3);tt[c]=[lo,mid,hi];cm=design.matrix(tt);delta=cm[0]-2*cm[1]+cm[2];ee,ss=contrast(delta[None,:]);nonlinear.append(dict(endpoint=end,variable=c,low_x=lo,middle_x=mid,high_x=hi,curvature_contrast_C=ee[0],CI_low=ee[0]-1.96*ss[0],CI_high=ee[0]+1.96*ss[0],definition='f(low)-2f(midpoint)+f(high); pointwise exploratory not multiple-adjusted'))
 for a,b in design.pairs:
  ax=np.linspace(q[a].quantile(.05),q[a].quantile(.95),12);bx=np.linspace(q[b].quantile(.05),q[b].quantile(.95),12)
  for i,x in enumerate(ax):
   for j,z in enumerate(bx):
    tt=pd.DataFrame([reference]*4);tt[a]=[x,x,reference[a],reference[a]];tt[b]=[z,reference[b],z,reference[b]];m=design.matrix(tt);delta=m[0]-m[1]-m[2]+m[3];e,se=contrast(delta[None,:]);support=int((q[a].between(x-(ax[1]-ax[0])/2,x+(ax[1]-ax[0])/2)&q[b].between(z-(bx[1]-bx[0])/2,z+(bx[1]-bx[0])/2)).sum());surfaces.append(dict(endpoint=end,variable1=a,variable2=b,x=x,y=z,n_local_events=support,interaction_C=e[0] if support>=20 else np.nan,CI_low=e[0]-1.96*se[0] if support>=20 else np.nan,CI_high=e[0]+1.96*se[0] if support>=20 else np.nan,unsupported=support<20,definition='4-corner conditional interaction contrast vs marginal medians'))
 # Observable linear correlation; basis overlap diagnostic from sample fitted design, not mgcv concurvity.
 corr=q[VARS+LC].corr();save(corr.rename_axis('variable').reset_index(),f'gamm/{end}_predictor_correlations.csv');overlap=[]
 for name,idx in groups.items():
  if not name.startswith(('smooth','tensor')):continue
  other=np.setdiff1d(np.arange(p),idx);v=C[:,idx]@beta[idx];vv=v-v.mean();cc=C[:,other];coef=np.linalg.lstsq(ctc[np.ix_(other,other)]+np.eye(len(other))*1e-7,cc.T@v,rcond=None)[0];err=v-cc@coef;overlap.append(dict(term=name,basis_fitted_contribution_R2_from_other_terms=1-float(err@err)/max(float(vv@vv),1e-12),definition='design overlap diagnostic; not mgcv concurvity'))
 save(overlap,f'gamm/{end}_basis_overlap.csv');save(nonlinear,f'gamm/{end}_nonlinearity_contrasts.csv');dest=OUT/'gamm';dest.mkdir(exist_ok=True);joblib.dump(dict(design_state=design.__dict__,beta=beta,block_sandwich_covariance=sandwich,conditional_empirical_bayes_covariance=posterior,log_lambda=res.x,groups=glist),dest/f'{end}_fitted_gamm.joblib');parquet(q[['event_id','site_id','event_year','block_200km']].assign(fitted=C@beta,residual=resid),dest/f'{end}_fit_predictions.parquet');return rows,curves,surfaces
def run():
 d=read(OUT/'V410_EVENT_DRIVER_DATASET.parquet');rows=[];curves=[];surfaces=[]
 for end in ['E1','E3','E2']:
  dest=OUT/f'gamm/{end}_complete.json'
  if dest.exists():
   a=json.loads(dest.read_text());rows.extend(a['summary']);curves.extend(a['curves']);surfaces.extend(a['surfaces']);continue
  a,b,c=fit(d[d['target_'+end].notna()].reset_index(drop=True),end);js(dict(summary=a,curves=b,surfaces=c),dest);rows.extend(a);curves.extend(b);surfaces.extend(c);print('GAMM_COMPLETE',end,a[0],flush=True)
 save(rows,'V410_GAMM_MODEL_SUMMARY.csv');save(curves,'V410_GAMM_SMOOTH_EFFECTS.csv');save(surfaces,'V410_GAMM_INTERACTIONS.csv');ledger('V410_GAMM_INPUT_SHA256.csv');js({'status':'COMPLETE','implementation':'actual Gaussian spline mixed model with REML, not mgcv'},OUT/'V410_GAMM_COMPLETE.json')
if __name__=='__main__':run()

