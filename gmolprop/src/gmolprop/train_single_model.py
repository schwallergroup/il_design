# hydra
from pathlib import Path

import hydra
from omegaconf import OmegaConf

import gmolprop.inference
import gmolprop.training
import gmolprop.utils.omegaconf_resolvers
from gmolprop.applicability_domain_methods.support_vector_machine.ocsvm import SVM_AD
from gmolprop.data_processing import PyGDataModule
from gmolprop.models.deep_eos_net import DeepEOSNet
from gmolprop.models.graph_neural_network import GNN
from gmolprop.models.graph_neural_networkAntoine import GNN_Antoine
from gmolprop.pyg_molgraph import PyGMolgraphDataset

# project-packages
from gmolprop.utils import analyze_mol_data, analyze_results, transfer_learning, utils

model_catalog = {
    'GNN': GNN,
    'DeepEOSNet': DeepEOSNet,
    'GNN_Antoine': GNN_Antoine,
}


AD_catalog = {'SVM': SVM_AD}


@hydra.main(
    version_base='1.1',
    config_path='../../configs',
    config_name='Vapor_pressure_NIST',  #'MolarVolumeMix_NIST', 'Vapor_pressure_NIST', 'Vapor_pressure_NIST', 'IL_AC'
)
def single_model_run(cfg):
    # 1. Set ups
    print(cfg)
    ## Set seed
    utils.seed_everything(cfg.random_seed, cfg.Model.full_deterministic)
    if cfg.verbose:
        print(f'\nSet seed to: {cfg.random_seed}.')

    ## If transfer learning, get pretrained model and config
    pre_model_path, pre_cfg = None, None
    if cfg.Transfer_learning.active:
        # Check model path
        pre_model_path = utils.check_model_path(
            cfg.Transfer_learning.pretrained_model_path
        )
        # Get config
        pre_cfg = utils.load_config(
            config_path=cfg.Transfer_learning.pretrained_config_path,
            model_path=pre_model_path,
        )
        # Update cfg
        cfg.Transfer_learning.pretrained_model_path = pre_model_path
        # Check consistency of pretrained model and model to be trained
        # TODO: model structure and hyperparameters & data transformation should align

    ## Setup results dirs
    trained_models = {}
    results = {}

    # 2. Data
    if cfg.verbose:
        print('\nStart data preprocessing ...')

    ## Sanity check data
    analyze_mol_data.sanity_check_pipeline(data_args=cfg.Data)

    ## Get mol features for graph processing
    if cfg.Transfer_learning.active:
        mol_features = analyze_mol_data.get_mol_features_from_cfg(pre_cfg)
        cfg = transfer_learning.update_data_transformation_cfg(cfg, pre_cfg)
    else:
        mol_features = analyze_mol_data.extract_mol_features(data_args=cfg.Data)

    ## Data to PyG molecular graphs
    dataset = PyGMolgraphDataset(
        root=f'{cfg.Data.path}', args=cfg.Data, mol_features=mol_features
    )
    ### optional: usually None
    val_dataset = None
    if cfg.Data.val_path:
        val_dataset = PyGMolgraphDataset(
            root=f'{cfg.Data.val_path}', args=cfg.Data, mol_features=mol_features
        )
    ### optional: if external test set
    test_dataset = None
    if cfg.Data.test_path:
        test_dataset = PyGMolgraphDataset(
            root=f'{cfg.Data.test_path}', args=cfg.Data, mol_features=mol_features
        )

    ## Define data set splits
    datamodule = PyGDataModule(
        config=cfg, dataset=dataset, val_dataset=val_dataset, test_dataset=test_dataset
    )
    ## Hyperparameter settings: Update config with data specific info required for model init (this might depend on the model, TODO)
    cfg = datamodule.update_config_w_data_features(cfg)

    # 3. Model

    ## Init model
    model = model_catalog[cfg.Model.type](**dict(cfg.Model))
    # If transfer learning, load parameters
    if cfg.Transfer_learning.active:
        model = transfer_learning.load_pretrained_params(model, pre_model_path)
        model = transfer_learning.freeze(model, cfg.Transfer_learning)
    if cfg.verbose:
        print(model)

    ## Train model
    model = gmolprop.training.train_model(
        args=cfg,
        model=model,
        datamodule=datamodule,
    )
    trained_models['Prediction_model'] = model

    ## Infer model
    model_results = gmolprop.inference.eval_datamodule(
        args=cfg, datamodule=datamodule, model=model
    )
    results['Prediction_results'] = model_results

    ## Save final config
    save_path = Path.cwd() / cfg.save_dir / 'config.yaml'
    with save_path.open('w+') as f:
        OmegaConf.save(cfg, f)

    # 4. Post-training steps

    ## Optional: Train applicability domain
    if cfg.Applicability_domain.method is not None:
        if cfg.Applicability_domain.type == 'post-training':
            # Init AD
            ad_model = AD_catalog[cfg.Applicability_domain.method]()
            # Train AD
            ad_model.train(args=cfg, model=model, datamodule=datamodule)
            trained_models['AD_model'] = model
            # Infer AD
            ad_results = ad_model.infer(args=cfg, model=model, datamodule=datamodule)
            results['AD_results'] = ad_results
        else:
            print(
                f'Applicability method {cfg.Applicability_domain.method} can not be applied after training.'
            )

    # 5. Save and analyze results
    utils.save_results(args=cfg, results=results)
    if cfg.Result_analysis.plotting:
        analyze_results.create_plots(args=cfg, results=results['Prediction_results'])

    return datamodule, trained_models, results


if __name__ == '__main__':
    single_model_run()
