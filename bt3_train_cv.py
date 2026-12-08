import os
import pickle
import logging
from concurrent.futures import ProcessPoolExecutor
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from bt3_features import read_wav,get_mf,save_csv
logging.getLogger('hmmlearn').setLevel(logging.ERROR)
Vow=['a','e','i','o','u']
Nmf_lst=[13,26,39]
Nst_lst=[3,4,5]
Nmx_lst=[1,2,3]
X_all=[]
Y_all=[]
G_all=[]
Mod_dic={}
Hist_dic={}
Res_lst=[]
Cfg_lst=[]
Seg_lst=[]
Frm_lst=[]
def load_dat(tr_dir):
	global X_all,Y_all,G_all
	X_all.clear()
	Y_all.clear()
	G_all.clear()
	for sp in sorted(os.listdir(tr_dir)):
		sp_dir=os.path.join(tr_dir,sp)
		if not os.path.isdir(sp_dir): continue
		for v in Vow:
			fp=os.path.join(sp_dir,f'{v}.wav')
			if not os.path.isfile(fp): continue
			Sig,sr=read_wav(fp)
			X_all.append(get_mf(Sig,sr,n_mf=39,cmn=False))
			Y_all.append(v)
			G_all.append(sp)
	return X_all,Y_all,G_all
def fit_one(Seq_lst,n_st,n_mx,n_it=40,tol_val=1e-2,n_kn=5):
	global Seg_lst
	Seg_lst=[[] for _ in range(n_st)]
	for X in Seq_lst:
		t_len=X.shape[0]
		Edg=np.linspace(0,t_len,n_st+1,dtype=int)
		for s in range(n_st):
			Prt=X[Edg[s]:max(Edg[s]+1,Edg[s+1])]
			if len(Prt)>0: Seg_lst[s].append(Prt)
	Stk=np.vstack(Seq_lst)
	nf=Stk.shape[1]
	Gvar=np.var(Stk,axis=0)+1e-2
	Mn=np.zeros((n_st,n_mx,nf))
	Cv=np.zeros((n_st,n_mx,nf))
	Wt=np.full((n_st,n_mx),1.0/n_mx)
	for s in range(n_st):
		Xs=np.vstack(Seg_lst[s])
		if Xs.shape[0]>=n_mx and n_mx>1:
			Km=KMeans(n_clusters=n_mx,random_state=42,n_init=n_kn).fit(Xs)
			Mn[s]=Km.cluster_centers_
			for k in range(n_mx):
				Xk=Xs[Km.labels_==k]
				Cv[s,k]=np.var(Xk,axis=0)+1e-2 if len(Xk)>1 else Gvar
				Wt[s,k]=max(1e-3,len(Xk)/len(Xs))
			Wt[s]/=Wt[s].sum()
		else:
			Mn[s]=np.mean(Xs,axis=0)
			Cv[s]=np.var(Xs,axis=0)+1e-2 if len(Xs)>1 else Gvar
	St=np.zeros(n_st)
	St[0]=1.0
	Tr=np.zeros((n_st,n_st))
	for i in range(n_st-1):
		Tr[i,i]=0.5
		Tr[i,i+1]=0.5
	Tr[-1,-1]=1.0
	Mod=hmm.GMMHMM(n_components=n_st,n_mix=n_mx,covariance_type='diag',n_iter=n_it,tol=tol_val,covars_prior=0.0,covars_weight=0.5,transmat_prior=Tr+0.5,params='tmcw',init_params='',random_state=42)
	Mod.startprob_=St
	Mod.transmat_=Tr
	Mod.weights_=Wt
	Mod.means_=Mn
	Mod.covars_=Cv
	Mod.fit(Stk,[x.shape[0] for x in Seq_lst])
	return Mod
def eval_cfg(Arg):
	n_mf,n_st,n_mx,X_raw,Y_raw,G_raw=Arg
	X_sub=[x[:,:n_mf] for x in X_raw]
	Gkf=GroupKFold(n_splits=4)
	Acc_lst=[]
	for Tr_idx,Va_idx in Gkf.split(X_sub,Y_raw,G_raw):
		Mods={}
		for v in Vow:
			Seqs=[X_sub[i] for i in Tr_idx if Y_raw[i]==v]
			Mods[v]=fit_one(Seqs,n_st,n_mx,n_it=40,tol_val=1e-2,n_kn=5)
		ok=0
		for i in Va_idx:
			Sc={k:Mods[k].score(X_sub[i]) for k in Vow}
			if max(Sc,key=Sc.get)==Y_raw[i]: ok+=1
		Acc_lst.append(100.0*ok/len(Va_idx))
	return n_mf,n_st,n_mx,float(np.mean(Acc_lst)),float(np.std(Acc_lst))
def plot_cv(Rows,out_pth):
	Fig,Axs=plt.subplots(1,3,figsize=(13.5,4.2),sharey=True)
	for ax_i,n_mf in enumerate(Nmf_lst):
		Mat=np.zeros((len(Nst_lst),len(Nmx_lst)))
		for r in Rows:
			if r[0]==n_mf: Mat[Nst_lst.index(r[1]),Nmx_lst.index(r[2])]=r[3]
		Ax=Axs[ax_i]
		Im=Ax.imshow(Mat,cmap='YlGnBu',vmin=60,vmax=100)
		Ax.set_xticks(range(len(Nmx_lst)))
		Ax.set_xticklabels(Nmx_lst)
		Ax.set_yticks(range(len(Nst_lst)))
		Ax.set_yticklabels(Nst_lst)
		Ax.set_xlabel('nMixes')
		if ax_i==0: Ax.set_ylabel('nStates')
		Ax.set_title(f'N_MFCC = {n_mf}',fontweight='bold')
		for i in range(len(Nst_lst)):
			for j in range(len(Nmx_lst)):
				clr='white' if Mat[i,j]>82 else '#111827'
				Ax.text(j,i,f'{Mat[i,j]:.1f}%',ha='center',va='center',color=clr,fontsize=9.5,fontweight='bold')
	Fig.colorbar(Im,ax=Axs,fraction=0.02,pad=0.03,label='CV Accuracy (%)')
	Fig.suptitle('Kết quả 4-fold Cross-Validation theo {N_MFCC, nStates, nMixes}',fontsize=12.5,fontweight='bold',y=1.03)
	plt.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
def plot_em(Hist,out_pth):
	Fig,Axs=plt.subplots(1,5,figsize=(16,3.4))
	for idx,v in enumerate(Vow):
		Ax=Axs[idx]
		H=Hist[v]
		Ax.plot(range(1,len(H)+1),H,marker='o',markersize=3,linewidth=1.8,color='#2563EB')
		Ax.set_title(f'Nguyên âm /{v}/',fontweight='bold')
		Ax.set_xlabel('Vòng lặp EM')
		if idx==0: Ax.set_ylabel('Log-likelihood')
		Ax.grid(True,alpha=0.25)
	Fig.suptitle('Đường cong hội tụ hàm mục tiêu EM qua các vòng lặp (Re-train toàn bộ tập huấn luyện)',fontsize=12,fontweight='bold',y=1.04)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
def plot_gmm(X_sub,Y_raw,Mods,out_pth):
	global Frm_lst
	Frm_lst.clear()
	Lbl=[]
	for x,y in zip(X_sub,Y_raw):
		Frm_lst.append(x)
		Lbl.extend([y]*len(x))
	Mat=np.vstack(Frm_lst)
	Lbl_arr=np.array(Lbl)
	Pca=PCA(n_components=2,random_state=42)
	Pts_pca=Pca.fit_transform(Mat)
	Vr=Pca.explained_variance_ratio_
	Fig,Axs=plt.subplots(1,2,figsize=(14,5.6))
	Cmap=plt.get_cmap('tab10')
	for idx,v in enumerate(Vow):
		Msk=Lbl_arr==v
		Clr=Cmap(idx)
		Axs[0].scatter(Mat[Msk,1],Mat[Msk,2],s=10,alpha=0.28,color=Clr,label=f'/{v}/')
		Mn=Mods[v].means_.reshape(-1,Mat.shape[1])
		Axs[0].scatter(Mn[:,1],Mn[:,2],s=95,marker='*',color=Clr,edgecolors='#111827',linewidths=0.9)
		Axs[1].scatter(Pts_pca[Msk,0],Pts_pca[Msk,1],s=10,alpha=0.28,color=Clr,label=f'/{v}/')
		Mn_pca=Pca.transform(Mn)
		Axs[1].scatter(Mn_pca[:,0],Mn_pca[:,1],s=95,marker='*',color=Clr,edgecolors='#111827',linewidths=0.9)
	Axs[0].set_xlabel('MFCC c1')
	Axs[0].set_ylabel('MFCC c2')
	Axs[0].set_title('Không gian 2D (c1, c2) và tâm GMM states (sao)',fontweight='bold')
	Axs[0].grid(True,alpha=0.25)
	Axs[0].legend(frameon=True,fontsize=9)
	Axs[1].set_xlabel(f'PC1 ({Vr[0]*100:.1f}%)')
	Axs[1].set_ylabel(f'PC2 ({Vr[1]*100:.1f}%)')
	Axs[1].set_title('Không gian PCA 2D và tâm GMM states (sao)',fontweight='bold')
	Axs[1].grid(True,alpha=0.25)
	Axs[1].legend(frameon=True,fontsize=9)
	Fig.suptitle('Trực quan hóa phân bố 5 nguyên âm và tâm các state GMM trên không gian 2D',fontsize=12.5,fontweight='bold',y=1.02)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
def main():
	global Res_lst,Cfg_lst,Mod_dic,Hist_dic
	Base=os.path.dirname(os.path.abspath(__file__))
	tr_dir=os.path.join(Base,'datasets','Dataset_vowels','NguyenAmHuanLuyen-16k')
	out_dir=os.path.join(Base,'outputs')
	mod_dir=os.path.join(Base,'models')
	os.makedirs(out_dir,exist_ok=True)
	os.makedirs(mod_dir,exist_ok=True)
	load_dat(tr_dir)
	Cfg_lst.clear()
	for n_mf in Nmf_lst:
		for n_st in Nst_lst:
			for n_mx in Nmx_lst: Cfg_lst.append((n_mf,n_st,n_mx,X_all,Y_all,G_all))
	nw=min(8,os.cpu_count() or 4)
	with ProcessPoolExecutor(max_workers=nw) as Ex:
		Res_lst=list(Ex.map(eval_cfg,Cfg_lst))
	Res_srt=sorted(Res_lst,key=lambda r:(-round(r[3],6),r[0]*r[1]*r[2]))
	Out_lst=[[r[0],r[1],r[2],f'{r[3]:.2f}',f'{r[4]:.2f}'] for r in Res_lst]
	save_csv(Out_lst,['N_MFCC','nStates','nMixes','CV_Accuracy_Pct','CV_Std_Pct'],os.path.join(out_dir,'bt3_cv_results.csv'))
	plot_cv(Res_lst,os.path.join(out_dir,'bt3_cv_heatmap.png'))
	Best=Res_srt[0]
	n_mf,n_st,n_mx,cv_acc,cv_std=Best
	print(f'Best CV config: N_MFCC={n_mf}, nStates={n_st}, nMixes={n_mx} -> CV={cv_acc:.2f}% (+/-{cv_std:.2f}%)')
	X_sub=[x[:,:n_mf] for x in X_all]
	Mod_dic.clear()
	Hist_dic.clear()
	for v in Vow:
		Seqs=[X_sub[i] for i in range(len(X_sub)) if Y_all[i]==v]
		Mod=fit_one(Seqs,n_st,n_mx,n_it=100,tol_val=1e-4,n_kn=10)
		Mod_dic[v]=Mod
		Hist_dic[v]=list(Mod.monitor_.history)
		print(f'Re-trained /{v}/: iters={Mod.monitor_.iter}, final_ll={Hist_dic[v][-1]:.2f}')
	plot_em(Hist_dic,os.path.join(out_dir,'bt3_em_convergence.png'))
	plot_gmm(X_sub,Y_all,Mod_dic,os.path.join(out_dir,'bt3_2d_gmm_states.png'))
	Pkg={'models':dict(Mod_dic),'best_cfg':{'n_mfcc':n_mf,'n_states':n_st,'n_mixes':n_mx,'cv_acc':cv_acc,'cv_std':cv_std},'history':dict(Hist_dic),'cv_results':Res_lst}
	with open(os.path.join(mod_dir,'bt3_best_model.pkl'),'wb') as f: pickle.dump(Pkg,f)
if __name__=='__main__':
	main()
