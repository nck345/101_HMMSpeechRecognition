import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import time
import pickle
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from hmmlearn import hmm
from bt4_features import load_lbl,load_dat,aug_dat,get_nst,save_csv,save_cm,Phon_map
logging.getLogger('hmmlearn').setLevel(logging.ERROR)
Dat_g=None
Idx_lst=list(range(1,53))
def init_wrk(dat):
	global Dat_g
	Dat_g=dat
def fit_one(Seq_lst,n_st,n_mx,n_it=25,tol_val=0.2,cws=1.0,mcv=0.15,seed=42):
	dim=Seq_lst[0].shape[1]
	Sp_arr=np.zeros(n_st)
	Sp_arr[0]=1.0
	Tr_arr=np.zeros((n_st,n_st))
	for i in range(n_st):
		if i==n_st-1: Tr_arr[i,i]=1.0
		else: Tr_arr[i,i],Tr_arr[i,i+1]=0.6,0.4
	Bkt_lst=[[] for _ in range(n_st)]
	for X in Seq_lst:
		L=len(X)
		Edg=np.linspace(0,L,n_st+1,dtype=int)
		for s in range(n_st):
			a,b=Edg[s],Edg[s+1]
			if b<=a:
				b=min(L,a+1)
				a=max(0,b-1)
			Bkt_lst[s].append(X[a:b])
	G_stk=np.vstack(Seq_lst)
	G_mn=np.mean(G_stk,axis=0)
	G_vr=np.maximum(np.var(G_stk,axis=0),mcv)
	Wt_arr=np.full((n_st,n_mx),1.0/n_mx)
	Mn_arr=np.zeros((n_st,n_mx,dim))
	Cv_arr=np.zeros((n_st,n_mx,dim))
	for s in range(n_st):
		Sd=np.vstack(Bkt_lst[s]) if len(Bkt_lst[s])>0 else G_stk
		Sm,Sv=(np.mean(Sd,axis=0),np.maximum(np.var(Sd,axis=0),mcv)) if len(Sd)>=2 else (G_mn,G_vr)
		if n_mx==1 or len(Sd)<n_mx*2:
			for m in range(n_mx):
				Mn_arr[s,m]=Sm+(m-(n_mx-1)/2.0)*0.05*np.sqrt(Sv)
				Cv_arr[s,m]=Sv
		else:
			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				Km=KMeans(n_clusters=n_mx,n_init=3,random_state=seed).fit(Sd)
			for m in range(n_mx):
				Pts=Sd[Km.labels_==m]
				Mn_arr[s,m]=np.mean(Pts,axis=0) if len(Pts)>0 else Sm
				Cv_arr[s,m]=np.maximum(np.var(Pts,axis=0),mcv) if len(Pts)>=2 else Sv
	Cw_arr=np.broadcast_to(cws*G_vr,(n_st,n_mx,dim)).copy()
	Cp_arr=np.full((n_st,n_mx,dim),cws-1.0)
	Mod=hmm.GMMHMM(
		n_components=n_st,n_mix=n_mx,covariance_type='diag',
		n_iter=n_it,tol=tol_val,min_covar=mcv,
		weights_prior=1.5,covars_prior=Cp_arr,covars_weight=Cw_arr,
		transmat_prior=Tr_arr+0.5,params='tmcw',init_params='',
		random_state=seed
	)
	Mod.startprob_=Sp_arr
	Mod.transmat_=Tr_arr
	Mod.weights_=Wt_arr
	Mod.means_=Mn_arr
	Mod.covars_=Cv_arr
	Len_lst=[len(x) for x in Seq_lst]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		Mod.fit(G_stk,Len_lst)
	return Mod
def fit_job(Arg):
	wid,Seq_lst,n_st,n_mx,n_it,tol_val,cws,mcv=Arg
	return wid,fit_one(Seq_lst,n_st,n_mx,n_it,tol_val,cws,mcv)
def eval_job(Arg):
	cfg_idx,st_key,n_mx,fld_idx,Tr_idx,Va_idx=Arg
	X_all,Y_all=Dat_g
	Mod_dic={}
	for wid in Idx_lst:
		Seq_lst=[X_all[i] for i in Tr_idx if Y_all[i]==wid]
		Mod_dic[wid]=fit_one(Seq_lst,get_nst(st_key,wid),n_mx,n_it=15,tol_val=0.8)
	Prd_lst=[]
	for i in Va_idx:
		X=X_all[i]
		Prd_lst.append(max(Idx_lst,key=lambda w:Mod_dic[w].score(X)))
	return cfg_idx,fld_idx,Va_idx,Prd_lst
def plot_cv(Mat_mn,Mat_sd,St_lst,Mx_lst,bst_rc,out_pth):
	Fig,Ax=plt.subplots(figsize=(7.5,5.8))
	vmin=max(50.0,float(np.floor(np.min(Mat_mn)-2.0)))
	vmax=min(100.0,float(np.ceil(np.max(Mat_mn)+2.0)))
	Im=Ax.imshow(Mat_mn,vmin=vmin,vmax=vmax,cmap=plt.cm.YlGnBu,aspect='auto')
	St_lbl=['phon (3..7)' if s=='phon' else str(s) for s in St_lst]
	Ax.set(xticks=range(len(Mx_lst)),yticks=range(len(St_lst)))
	Ax.set_xticklabels(Mx_lst,fontsize=10)
	Ax.set_yticklabels(St_lbl,fontsize=10)
	Ax.set_xlabel('nMixes',fontsize=11,fontweight='bold')
	Ax.set_ylabel('nStates',fontsize=11,fontweight='bold')
	Ax.set_title('5-fold Cross-Validation trên 52 từ (N_MFCC = 39)',fontsize=12,fontweight='bold',pad=10)
	mid=vmin+0.55*(vmax-vmin)
	for r in range(len(St_lst)):
		for c in range(len(Mx_lst)):
			cl='white' if Mat_mn[r,c]>mid else '#111827'
			Ax.text(c,r,f'{Mat_mn[r,c]:.2f}%\n(±{Mat_sd[r,c]:.2f})',ha='center',va='center',color=cl,fontsize=9.5,fontweight='bold')
	br,bc=bst_rc
	Ax.add_patch(patches.Rectangle((bc-0.48,br-0.48),0.96,0.96,fill=False,edgecolor='#dc2626',lw=2.5))
	Fig.colorbar(Im,ax=Ax,label='CV Accuracy (%)')
	plt.tight_layout()
	plt.savefig(out_pth,dpi=180,bbox_inches='tight')
	plt.close(Fig)
def plot_em(Mod_dic,Lbl_dic,out_pth):
	Rep_lst=[1,9,17,24,35,43,47,52]
	Fig,Axes=plt.subplots(2,4,figsize=(15,7.2))
	for ax,wid in zip(Axes.flat,Rep_lst):
		Hst=list(Mod_dic[wid].monitor_.history)
		It=np.arange(1,len(Hst)+1)
		ax.plot(It,Hst,marker='o',ms=3.2,lw=1.8,color='#1d4ed8')
		ax.set_title(f'VC{wid:03d}: {Lbl_dic[wid]} ({Mod_dic[wid].n_components} states)',fontsize=10,fontweight='bold')
		ax.set_xlabel('Vòng lặp EM',fontsize=8.5)
		ax.set_ylabel('Log-Likelihood',fontsize=8.5)
		ax.grid(True,alpha=0.3)
	Fig.suptitle('Đường cong hội tụ EM Log-Likelihood của các từ đại diện (Re-train 6x VTLN + đa nhiễu)',fontsize=13,fontweight='bold')
	plt.tight_layout()
	plt.savefig(out_pth,dpi=180,bbox_inches='tight')
	plt.close(Fig)
def plot_2d(X_all,Y_all,Mod_dic,Lbl_dic,out_pth):
	Rep_lst=[1,9,16,24,35,43,47,49,51,52]
	Cl_lst=plt.cm.tab10(np.linspace(0,1,len(Rep_lst)))
	All_stk=np.vstack(X_all)
	Pca=PCA(n_components=2,random_state=42)
	Pca.fit(All_stk)
	Vr=Pca.explained_variance_ratio_*100.0
	Fig,Axes=plt.subplots(1,2,figsize=(15.5,6.4))
	Ax0,Ax1=Axes
	for wid,cl in zip(Rep_lst,Cl_lst):
		Pts=np.vstack([X_all[i] for i in range(len(Y_all)) if Y_all[i]==wid])
		if len(Pts)>220:
			Sel=np.linspace(0,len(Pts)-1,220,dtype=int)
			Pts=Pts[Sel]
		Z=Pca.transform(Pts)
		Mu=Mod_dic[wid].means_.reshape(-1,Mod_dic[wid].means_.shape[-1])
		Zp=Pca.transform(Mu)
		nm=f'{wid:02d} {Lbl_dic[wid]}'
		Ax0.scatter(Pts[:,1],Pts[:,2],s=11,alpha=0.30,color=cl,label=nm)
		Ax0.scatter(Mu[:,1],Mu[:,2],s=115,marker='*',color=cl,edgecolors='#111827',lw=0.8,zorder=5)
		Ax1.scatter(Z[:,0],Z[:,1],s=11,alpha=0.30,color=cl,label=nm)
		Ax1.scatter(Zp[:,0],Zp[:,1],s=115,marker='*',color=cl,edgecolors='#111827',lw=0.8,zorder=5)
	Cen52=np.array([np.mean(Mod_dic[w].means_.reshape(-1,39),axis=0) for w in Idx_lst])
	Zc52=Pca.transform(Cen52)
	for i,w in enumerate(Idx_lst):
		if w not in Rep_lst:
			Ax0.scatter(Cen52[i,1],Cen52[i,2],s=22,color='#6b7280',alpha=0.45)
			Ax1.scatter(Zc52[i,0],Zc52[i,1],s=22,color='#6b7280',alpha=0.45)
	Ax0.set_title('Không gian MFCC (c1, c2) và tâm state GMM (sao)',fontsize=11,fontweight='bold')
	Ax0.set_xlabel('MFCC c1')
	Ax0.set_ylabel('MFCC c2')
	Ax0.legend(loc='best',fontsize=8,ncol=2)
	Ax0.grid(True,alpha=0.25)
	Ax1.set_title('Không gian PCA 2D của 10 từ tiêu biểu và 52 tâm từ',fontsize=11,fontweight='bold')
	Ax1.set_xlabel(f'PC1 ({Vr[0]:.1f}%)')
	Ax1.set_ylabel(f'PC2 ({Vr[1]:.1f}%)')
	Ax1.legend(loc='best',fontsize=8,ncol=2)
	Ax1.grid(True,alpha=0.25)
	Fig.suptitle('Trực quan hóa phân bố đặc trưng từ rời rạc và các state GMM trên không gian 2D',fontsize=13,fontweight='bold')
	plt.tight_layout()
	plt.savefig(out_pth,dpi=180,bbox_inches='tight')
	plt.close(Fig)
def bld_aug(Idx_sub,Y_all,Sig_lst,seed=42):
	Rng=np.random.default_rng(seed)
	By_w={w:[] for w in Idx_lst}
	for i in Idx_sub:
		wid=int(Y_all[i])
		Sig,sr=Sig_lst[i]
		By_w[wid].extend(aug_dat(Sig,sr,Rng,39))
	return By_w
def main():
	t0=time.time()
	base_dir=os.path.dirname(os.path.abspath(__file__))
	dat_root=os.path.join(base_dir,'datasets','Dataset_NhanDangTuRoiRac')
	tr_dir=os.path.join(dat_root,'train')
	lbl_pth=os.path.join(dat_root,'TextLabels.docx')
	out_dir=os.path.join(base_dir,'outputs')
	mod_dir=os.path.join(base_dir,'models')
	os.makedirs(out_dir,exist_ok=True)
	os.makedirs(mod_dir,exist_ok=True)
	Lbl_dic=load_lbl(lbl_pth)
	X_all,Y_all,G_all,Fn_all,Sig_lst=load_dat(tr_dir,39,ret_sig=True)
	print(f'Loaded {len(X_all)} clips across {len(np.unique(G_all))} speakers in {time.time()-t0:.1f}s',flush=True)
	Gkf=GroupKFold(n_splits=5)
	Fld_lst=list(Gkf.split(X_all,Y_all,G_all))
	St_lst=['3','4','5','6','7','phon']
	Mx_lst=[1,2,3]
	Cfg_lst=[(sk,nm) for sk in St_lst for nm in Mx_lst]
	Task_lst=[]
	for ci,(sk,nm) in enumerate(Cfg_lst):
		for fi,(tr_i,va_i) in enumerate(Fld_lst):
			Task_lst.append((ci,sk,nm,fi,tr_i,va_i))
	n_wrk=min(os.cpu_count() or 6,8)
	print(f'Running 5-fold GroupKFold across {len(Cfg_lst)} configs ({len(Task_lst)} jobs, {n_wrk} workers)...',flush=True)
	Prd_mat=np.zeros((len(Cfg_lst),len(Y_all)),dtype=int)
	Fld_acc=np.zeros((len(Cfg_lst),len(Fld_lst)))
	with ProcessPoolExecutor(max_workers=n_wrk,initializer=init_wrk,initargs=((X_all,Y_all),)) as Ex:
		Fut_lst=[Ex.submit(eval_job,T) for T in Task_lst]
		done_cnt=0
		for Fut in as_completed(Fut_lst):
			ci,fi,va_i,Prd_lst=Fut.result()
			Prd_mat[ci,va_i]=Prd_lst
			Fld_acc[ci,fi]=np.mean(np.array(Prd_lst)==Y_all[va_i])*100.0
			done_cnt+=1
			if done_cnt%15==0 or done_cnt==len(Task_lst): print(f'  CV progress: {done_cnt}/{len(Task_lst)} jobs ({time.time()-t0:.1f}s)',flush=True)
	Rows_cv=[]
	Mat_mn=np.zeros((len(St_lst),len(Mx_lst)))
	Mat_sd=np.zeros((len(St_lst),len(Mx_lst)))
	for ci,(sk,nm) in enumerate(Cfg_lst):
		r=ci//len(Mx_lst)
		c=ci%len(Mx_lst)
		mn=float(np.mean(Fld_acc[ci]))
		sd=float(np.std(Fld_acc[ci]))
		Mat_mn[r,c]=mn
		Mat_sd[r,c]=sd
		Rows_cv.append([39,sk,nm,f'{mn:.2f}',f'{sd:.2f}',*[f'{v:.2f}' for v in Fld_acc[ci]]])
	save_csv(Rows_cv,['N_MFCC','nStates','nMixes','CV_Mean_Pct','CV_Std_Pct','Fold0','Fold1','Fold2','Fold3','Fold4'],os.path.join(out_dir,'bt4_cv_results.csv'))
	bst_ci=int(max(range(len(Cfg_lst)),key=lambda k:(np.mean(Fld_acc[k]),-np.std(Fld_acc[k]),-Cfg_lst[k][1])))
	bst_sk,bst_mx=Cfg_lst[bst_ci]
	bst_rc=(bst_ci//len(Mx_lst),bst_ci%len(Mx_lst))
	bst_mn=float(np.mean(Fld_acc[bst_ci]))
	bst_sd=float(np.std(Fld_acc[bst_ci]))
	print(f'Best 5-fold CV (1x): N_MFCC=39, nStates={bst_sk}, nMixes={bst_mx} -> {bst_mn:.2f}% (+/-{bst_sd:.2f}%)',flush=True)
	plot_cv(Mat_mn,Mat_sd,St_lst,Mx_lst,bst_rc,os.path.join(out_dir,'bt4_cv_heatmap.png'))
	Prd_oof=Prd_mat[bst_ci]
	oof_acc=float(np.mean(Prd_oof==Y_all)*100.0)
	Rows_oof=[]
	for i in range(len(Y_all)):
		yt,yp=int(Y_all[i]),int(Prd_oof[i])
		Rows_oof.append([G_all[i],Fn_all[i],yt,Lbl_dic[yt],yp,Lbl_dic[yp],'Đúng' if yt==yp else 'Sai'])
	save_csv(Rows_oof,['Speaker','File','True_ID','True_Word','Pred_ID','Pred_Word','Result'],os.path.join(out_dir,'bt4_oof_predictions.csv'))
	Cm=save_cm(Y_all,Prd_oof,Idx_lst,Lbl_dic,f'Ma trận nhầm lẫn 5-fold OOF Bài 4 (nStates={bst_sk}, nMixes={bst_mx}, Acc={oof_acc:.2f}%)',os.path.join(out_dir,'bt4_oof_confusion_matrix.png'))
	Pairs=[]
	for i,wt in enumerate(Idx_lst):
		for j,wp in enumerate(Idx_lst):
			if i!=j and Cm[i,j]>0: Pairs.append((int(Cm[i,j]),wt,Lbl_dic[wt],wp,Lbl_dic[wp]))
	Pairs.sort(reverse=True)
	save_csv([[c,wt,lt,wp,lp] for c,wt,lt,wp,lp in Pairs[:20]],['Count','True_ID','True_Word','Pred_ID','Pred_Word'],os.path.join(out_dir,'bt4_oof_top_errors.csv'))
	re_st,re_mx='7',2
	By_full=bld_aug(range(len(Y_all)),Y_all,Sig_lst,42)
	with ProcessPoolExecutor(max_workers=n_wrk) as Ex:
		Mod_dic=dict(Ex.map(fit_job,[(w,By_full[w],get_nst(re_st,w),re_mx,25,0.2,1.0,0.15) for w in Idx_lst]))
	tr0_i,va0_i=Fld_lst[0]
	By_f0=bld_aug(tr0_i,Y_all,Sig_lst,42)
	with ProcessPoolExecutor(max_workers=n_wrk) as Ex:
		F0_dic=dict(Ex.map(fit_job,[(w,By_f0[w],get_nst(re_st,w),re_mx,22,0.2,1.0,0.15) for w in Idx_lst]))
	plot_em(Mod_dic,Lbl_dic,os.path.join(out_dir,'bt4_em_convergence.png'))
	plot_2d(X_all,Y_all,Mod_dic,Lbl_dic,os.path.join(out_dir,'bt4_2d_words_states.png'))
	Bnd={'Mod_dic':Mod_dic,'Lbl_dic':Lbl_dic,'Phon_map':Phon_map,'n_mf':39,'n_st':re_st,'n_mx':re_mx,'cv_st':bst_sk,'cv_mx':bst_mx,'cv_mn':bst_mn,'cv_sd':bst_sd,'F0_dic':F0_dic,'Va0_fn':[Fn_all[i] for i in va0_i]}
	with open(os.path.join(mod_dir,'bt4_best_model.pkl'),'wb') as f: pickle.dump(Bnd,f)
	print(f'Re-trained 6x VTLN+noise (nStates={re_st}, nMixes={re_mx}) & saved outputs in {time.time()-t0:.1f}s',flush=True)
if __name__=='__main__': main()
