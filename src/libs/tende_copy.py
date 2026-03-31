import numpy as np
import torch
import pytorch_lightning as pl
from libs.SDE import VP_SDE
from libs.util import EMA,concat_vect, deconcat, marginalize_data, cond_x_data , get_samples
from libs.info_measures import te_cond,te_cond_sigma,mi_cond,mi_cond_sigma
from models.mlp import UnetMLP_simple
import random


class TENDE(pl.LightningModule):

    def __init__(self,args,var_list, gt=None):
                     
        super(TENDE, self).__init__()

        self.args = args
        self.var_list = list(var_list.keys())
        self.sizes = list(var_list.values())
        self.gt = gt
        
        
        self.save_hyperparameters("args")

        
        if hasattr(args, 'hidden_dim')==False or args.hidden_dim == None:
            hidden_dim = self.calculate_hidden_dim()
        else:
            hidden_dim = args.hidden_dim
        
        if self.args.arch == "mlp":
            self.score = UnetMLP_simple(dim=np.sum(self.sizes), init_dim=hidden_dim, dim_mults=[],
                                        time_dim=hidden_dim, nb_var=len(var_list.keys()))
        else:
            raise NotImplementedError
        self.model_ema = EMA(self.score, decay=0.999) if self.args.use_ema else None

        self.sde = VP_SDE(importance_sampling=self.args.importance_sampling,
                          var_sizes=self.sizes,type =self.args.type
                          )
    
    
    def fit(self,train_loader,test_loader = None): #ch: by default I am using the train_loader
        if test_loader ==None:
            test_loader = train_loader ## train and test on the same dataset
        
        #self.test_samples = get_samples(test_loader,device="cuda"if self.args.accelerator == "gpu" else "cpu") ch: to see how it works
        args = self.args
        #CHECKPOINT_DIR = "{}/minde_{}/{}/seed_{}/".format(args.out_dir,args.type,args.benchmark, args.seed)
        
        trainer = pl.Trainer(#logger=pl.loggers.TensorBoardLogger(save_dir=CHECKPOINT_DIR),
                         #default_root_dir=CHECKPOINT_DIR,
                         accelerator=self.args.accelerator,
                         devices=self.args.devices,
                         max_epochs=self.args.max_epochs, # profiler="pytorch",
                         #check_val_every_n_epoch=self.args.check_val_every_n_epoch
                         )  
    
        trainer.fit(model=self, train_dataloaders=train_loader,
                val_dataloaders=test_loader
                )
    
    
    def on_fit_start(self):
        self.sde.set_device(self.device) 
        
    def training_step(self, batch, batch_idx):
        self.train()
        batch = random.choice(batch)
        loss = self.sde.train_step(batch, self.score_forward).mean()
        self.log("loss", loss)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx, dataloader_idx = random.choice([0, 1])):
        self.eval()
        loss = self.sde.train_step(batch, self.score_forward).mean()
        self.log("loss_test", loss)
        return {"loss": loss}

    def on_before_backward(self, loss: torch.Tensor) -> None:
        if self.model_ema:
            self.model_ema.update(self.score)

    
    
    
    def score_forward(self, x, t=None, mask=None, std=None):
        """
        Perform score inference on the input data.

        Args:
            x (torch.Tensor): Concatenated variables.
            t (torch.Tensor, optional): The time t. 
            mask (torch.Tensor, optional): The mask data.
            std (torch.Tensor, optional): The standard deviation to rescale the network output.

        Returns:
            torch.Tensor: The output score function (noise/std) if std !=None , else return noise .
        """

        if self.args.arch == "mlp":
          
            # MLP network requires the multitime vector
            #t = t.expand(mask.size()) * mask.clip(0, 1)
            t = t.expand(t.shape[0],mask.size(-1)) 
          
            marg = (- mask).clip(0, 1) ## max <0 
            cond = 1 - (mask.clip(0, 1)) - marg  ##mask ==0
             
            t = t * (1- cond)  + 0.0 * cond
            t = t* (1-marg) + 1 * marg

            return self.score(x, t=t, std=std)


    def score_inference(self, x, t=None, mask=None, std=None):
        """
        Perform score inference on the input data.

        Args:
            x (torch.Tensor): Concatenated variables.
            t (torch.Tensor, optional): The time t. 
            mask (torch.Tensor, optional): The mask data.
            std (torch.Tensor, optional): The standard deviation to rescale the network output.

        Returns:
            torch.Tensor: The output score function (noise/std) if std !=None , else return noise .
        """
        # Get the model to use for inference, use the ema model if use_ema is set to True

        score = self.model_ema.module if self.args.use_ema else self.score
        with torch.no_grad():
            score.eval()
            
            if self.args.arch == "mlp":
                t = t.expand(t.shape[0],mask.size(-1)) 
          
                marg = (- mask).clip(0, 1) ## max <0 
                cond = 1 - (mask.clip(0, 1)) - marg  ##mask ==0
             
                t = t * (1- cond)  + 0.0 * cond
                t = t* (1-marg) + 1 * marg

                
                return score(x, t=t, std=std)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.score.parameters(), lr=self.args.lr)
        return optimizer

    # def on_train_epoch_end(self) -> None:
    #     super().on_train_epoch_end()
    #     if self.current_epoch % self.args.test_epoch == 0 and self.current_epoch != 0 and self.current_epoch> self.args.warmup_epochs:
    #         self.logger_estimates()

    def infer_scores(self,z_t,t, data_0, std_w, masks): #ch:only receives one mask instead of the conditional and marginal
        

        with torch.no_grad():
            if self.args.type=="c":
                
                #ch: changed accordingly for the purposes of TE
                #ch: marginalize_data was modified
                #cond_x_data was not modified and should work straightaway
                cond_all_helper = cond_x_data(z_t, data_0, self.var_list[0]) #this sets the values of X_t and Y_t to not diffused
                cond_all = concat_vect(cond_all_helper) 
                cond_no_ext = concat_vect(marginalize_data(cond_all_helper, [self.var_list[-1]],fill_zeros=True)) #filling of zeros the part corresponding to Xt 
                
                #S: why the negative signs?
                s_cond_no_ext = -self.score_inference(cond_no_ext, t=t, mask=masks["conditional_self"], std=std_w).detach()
                s_cond_all = -self.score_inference(cond_all, t=t, mask=masks["conditional_full"], std=std_w).detach()
                return deconcat(s_cond_no_ext,self.var_list,self.sizes)[self.var_list[0]] , deconcat(s_cond_all,self.var_list,self.sizes)[self.var_list[0]]
                
            elif self.args.type=="j":
                
                cond_all_helper = cond_x_data(z_t, data_0, self.var_list[0]) #this sets the values of X_t and Y_t to not diffused
                cond_all = concat_vect(cond_all_helper) 
                cond_no_ext = concat_vect(marginalize_data(cond_all_helper, [self.var_list[-1]],fill_zeros=True)) #filling of zeros the part corresponding to Xt 
                marg = concat_vect(marginalize_data(cond_all_helper, [self.var_list[1], self.var_list[-1]],fill_zeros=True)) #filling of zeros the part corresponding to Yt and Xt

                s_cond_no_ext = -self.score_inference(cond_no_ext, t=t, mask=masks["conditional_self"], std=std_w).detach()
                s_cond_all = -self.score_inference(cond_all, t=t, mask=masks["conditional_full"], std=std_w).detach()
                s_marg = -self.score_inference(marg, t=t, mask=masks["marginal"], std=std_w).detach()
                return deconcat(s_cond_no_ext,self.var_list,self.sizes)[self.var_list[0]] , deconcat(s_cond_all,self.var_list,self.sizes)[self.var_list[0]], deconcat(s_marg,self.var_list,self.sizes)[self.var_list[0]]


    def compute_te(self, data=None, eps=1e-5): #S: to be renamed
        """
        Compute mutual information.

        Args:
            data (dict): A dictionary containing the input data.{x0:  , x1: , x2: , ...}
           

        Returns:
            tuple: A tuple containing the computed mutual information (Difference inside and difference outside).

        """
        self.eval()
        self.to("cuda" if self.args.accelerator == "gpu" else "cpu")
        # if data==None: ch: to see how it works
        #     data = self.test_samples
        self.sde.device = self.device
        var_list = list(data.keys())
        data_0 = {x_i: data[x_i].to(self.device) for x_i in var_list}
        z_0 = concat_vect(data_0)

        N = len(self.sizes)
        M = z_0.shape[0]

        te = []
        te_sigma = []
        
        masks = self.get_masks()

        for i in range(self.args.mc_iter):
            # Sample t
            if self.args.importance_sampling:
                t = (self.sde.sample_importance_sampling_t(
                    shape=(M, 1))).to(self.device)
            else:
                t = ((self.sde.T - eps) * torch.rand((M, 1)) + eps).to(self.device)
            _, g = self.sde.sde(t)
            # Sample from the SDE (pertrbe the data with noise at time)
            z_t, _, mean, std = self.sde.sample(z_0, t=t)
            
            std_w = None if self.args.importance_sampling else std 
            z_t = deconcat(z_t, self.var_list, self.sizes)
            
            #ch: now it is supposed to compute the mutual information
            #no_ext denotes that y_t is only conditioned on its past Y_t, whereas all denotes that it is conditioned on both X_t and Y_t
            if self.args.type =="c":
              
                s_cond_no_ext, s_cond_all = self.infer_scores(z_t,t, data_0, std_w, masks)
                
                te.append(
                    te_cond(s_marg=s_cond_no_ext,s_cond=s_cond_all,g=g,importance_sampling=self.args.importance_sampling)
                )
                te_sigma.append(
                     te_cond_sigma(s_marg=s_cond_no_ext,s_cond=s_cond_all,
                                   g=g,mean=mean,std=std,x_t= z_t[self.var_list[0]],sigma=self.args.sigma,
                                   importance_sampling=self.args.importance_sampling)
                )
                
            #here marg denotes that there is no conditioning, that is, it is the score only for y_t
            elif self.args.type=="j":
                s_cond_no_ext, s_cond_all, s_marg = self.infer_scores(z_t,t, data_0, std_w, masks)
                
                #without using gaussian as means to compute entropy
                mi_cond_all = mi_cond(s_marg, s_cond_all, g, self.args.importance_sampling)
                mi_cond_no_ext = mi_cond(s_marg, s_cond_no_ext, g, self.args.importance_sampling)

                te.append(mi_cond_all - mi_cond_no_ext)

                #using gaussian as mean to compute entropy
                mi_cond_all_sigma = mi_cond_sigma(s_marg=s_marg,s_cond=s_cond_all,
                                   g=g,mean=mean,std=std,x_t= z_t[self.var_list[0]],sigma=self.args.sigma,
                                   importance_sampling=self.args.importance_sampling)
                mi_cond_no_ext_sigma = mi_cond_sigma(s_marg=s_marg,s_cond=s_cond_no_ext,
                                   g=g,mean=mean,std=std,x_t= z_t[self.var_list[0]],sigma=self.args.sigma,
                                   importance_sampling=self.args.importance_sampling)
                
                te_sigma.append(mi_cond_all_sigma - mi_cond_no_ext_sigma)
            

        te_hat, te_sigma_hat = np.mean(te),np.mean(te_sigma)

        if self.args.log:
            with open(self.args.log_path, "a") as f:
                f.write(f"{self.args.task},{self.args.lam},{self.args.type},{te_hat},{te_sigma_hat},{self.gt}\n")

        return te_hat, te_sigma_hat
    

    def get_masks(self):
        """_summary_
        Returns:
            dict , dict :  marginal masks, conditional masks 
        """
        #ch: the current values of the target time series are difussed, the rest that needs to be computed is
        #the marginal score for the past of the target and the from and the conditional score only for the past of the target
        
        mask = {"conditional_full": torch.tensor([1, 0, 0]).to(self.device), 
                "conditional_self": torch.tensor([1, 0, -1]).to(self.device)}
        
        if self.args.type == "j":
            mask.update({"marginal": torch.tensor([1, -1, -1]).to(self.device)})

        return mask
        

    def calculate_hidden_dim(self):
        # return dimensions for the hidden layers
        if self.args.arch == "mlp":
            dim = np.sum(self.sizes)
            if dim <= 10:
                hidden_dim = 64
            elif dim <= 50:
                hidden_dim = 128
            else:
                hidden_dim = 256
            return hidden_dim
        



    # def logger_estimates(self):
 
    #     mi, mi_sigma = self.compute_mi(data=self.test_samples)

    #     print("Epoch: ",self.current_epoch," GT: ",np.round( self.gt, decimals=3 )  if self.gt != None else "Not given", "MINDE_estimate: ",np.round( mi, decimals=3 ),"MINDE_sigma_estimate: ",np.round( mi_sigma, decimals=3 ) )

    #     self.logger.experiment.add_scalars('Measures/mi',
    #                                                {'gt': self.gt if self.gt != None else 0,
    #                                                 'minde': mi,"minde_sigma":mi_sigma,
    #                                                 }, global_step=self.global_step)

    