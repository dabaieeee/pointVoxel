import argparse
import os
import random
import shutil


def prepare():
    from utils.common import get_save_path
    from utils.config import configs
    from utils.device import set_cuda_visible_devices

    # since PyTorch jams device selection, we have to parse args before import torch (issue #26790)
    parser = argparse.ArgumentParser()
    # parser.add_argument('configs', nargs='+')
    parser.add_argument('--configs', default=None, nargs='+')
    parser.add_argument('--devices', default=None)
    # parser.add_argument('--devices', default=None)
    parser.add_argument('--evaluate', default=False, action='store_true')

    # 权重保存位置
    parser.add_argument('--save_path', default=None, help='Override save path for checkpoints')

    # 忽略之前的权重文件，从头开始训练
    parser.add_argument('--ignore_cp', default=False, action='store_true', help='Do not resume from checkpoint')

    # 下面这几个好像不加也行，用命令行直接给 config 传参也可以
    # # 添加 use_multiscale 参数
    # parser.add_argument('--use_multiscale', default=False, 
    #                     help='Use PVConvMultiScale module instead of standard PVConv')

    # 添加困难类别增强参数
    parser.add_argument('--hard_category_mining', action='store_true', 
                        help='Enable hard category mining')
    parser.add_argument('--hard_category_update_freq', type=int, default=100,
                        help='Frequency for updating hard category weights')

    args, opts = parser.parse_known_args()
    if args.devices is not None and args.devices != 'cpu':
        gpus = set_cuda_visible_devices(args.devices)
    else:
        gpus = []

    print(f'==> loading configs from {args.configs}')
    configs.update_from_modules(*args.configs)
    # # define save path
    # configs.train.save_path = get_save_path(*args.configs, prefix='runs')

    # # 将 use_multiscale 参数添加到 configs
    # configs.use_multiscale = args.use_multiscale
    # print(f'==> Using PVConvMultiScale: {configs.use_multiscale}')

    # 困难类别增强学习"（Hard Category Mining）模块
    configs.hard_category_mining = args.hard_category_mining
    configs.hard_category_update_freq = args.hard_category_update_freq

    # 模型保存位置，覆盖之前的逻辑
    if args.save_path is not None:
        configs.train.save_path = args.save_path
    else:
        configs.train.save_path = get_save_path(*args.configs, prefix='runs')

    # override configs with args
    configs.update_from_arguments(*opts)
    if len(gpus) == 0:
        configs.device = 'cpu'
        configs.device_ids = []
    else:
        configs.device = 'cuda'
        configs.device_ids = gpus
    # 如果指定了评估模式且评估函数存在,更新数据集配置;否则将评估配置设为None。
    if args.evaluate and configs.evaluate.fn is not None:
        if 'dataset' in configs.evaluate:
            for k, v in configs.evaluate.dataset.items():
                configs.dataset[k] = v
    else:
        configs.evaluate = None

    if configs.evaluate is None:
        metrics = []
        if 'metric' in configs.train and configs.train.metric is not None:
            metrics.append(configs.train.metric)
        if 'metrics' in configs.train and configs.train.metrics is not None:
            for m in configs.train.metrics:
                if m not in metrics:
                    metrics.append(m)
        configs.train.metrics = metrics
        configs.train.metric = None if len(metrics) == 0 else metrics[0]

        save_path = configs.train.save_path
        configs.train.checkpoint_path = os.path.join(save_path, 'latest.pth.tar')
        configs.train.checkpoints_path = os.path.join(save_path, 'latest', 'e{}.pth.tar')
        configs.train.best_checkpoint_path = os.path.join(configs.train.save_path, 'best.pth.tar')
        best_checkpoints_dir = os.path.join(save_path, 'best')
        configs.train.best_checkpoint_paths = {
            m: os.path.join(best_checkpoints_dir, 'best.{}.pth.tar'.format(m.replace('/', '.')))
            for m in configs.train.metrics
        }
        os.makedirs(os.path.dirname(configs.train.checkpoints_path), exist_ok=True)
        os.makedirs(best_checkpoints_dir, exist_ok=True)
    else:
        # 确保最佳检查点路径存在并以.pth.tar结尾
        if 'best_checkpoint_path' not in configs.evaluate or configs.evaluate.best_checkpoint_path is None:
            if 'best_checkpoint_path' in configs.train and configs.train.best_checkpoint_path is not None:
                configs.evaluate.best_checkpoint_path = configs.train.best_checkpoint_path
            else:
                configs.evaluate.best_checkpoint_path = os.path.join(configs.train.save_path, 'best.pth.tar')
        assert configs.evaluate.best_checkpoint_path.endswith('.pth.tar')
        configs.evaluate.predictions_path = configs.evaluate.best_checkpoint_path.replace('.pth.tar', '.predictions')
        configs.evaluate.stats_path = configs.evaluate.best_checkpoint_path.replace('.pth.tar', '.eval.npy')

    if args.ignore_cp:
        configs.no_resume = args.ignore_cp
    return configs


def main():
    configs = prepare()

    # 评估检查: 如果配置中有评估函数且评估模式被激活，直接调用评估函数并返回，跳过训练过程。
    if configs.evaluate is not None:
        configs.evaluate.fn(configs)
        return

    import numpy as np
    import tensorboardX
    import torch
    import torch.backends.cudnn as cudnn
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from modules import HardCategoryLoss


    ################################
    # Train / Eval Kernel Function #
    ################################

    # train kernel
    def train(model, loader, criterion, optimizer, scheduler, current_step, writer):
        model.train()
        for inputs, targets in tqdm(loader, desc='train', ncols=0):
            # 处理输入
            # 检查inputs是否为字典类型。如果是字典，表示输入数据可能包含多个不同的输入（例如图像和文本），需要分别处理。
            if isinstance(inputs, dict):
                for k, v in inputs.items():
                    batch_size = v.size(0)
                    inputs[k] = v.to(configs.device, non_blocking=True)
            else:
                batch_size = inputs.size(0)
                inputs = inputs.to(configs.device, non_blocking=True)
            
            # 处理目标
            if isinstance(targets, dict):
                for k, v in targets.items():
                    targets[k] = v.to(configs.device, non_blocking=True)
            else:
                targets = targets.to(configs.device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)

            
            loss = criterion(outputs, targets)
            # 记录当前训练步骤的损失值，以便后续分析和可视化
            writer.add_scalar('loss/train', loss.item(), current_step)
            current_step += batch_size
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

    # evaluate kernel
    def evaluate(model, loader, split='test'):
        meters = {}
        for k, meter in configs.train.meters.items():
            meters[k.format(split)] = meter()
        model.eval()
        with torch.no_grad():
            for inputs, targets in tqdm(loader, desc=split, ncols=0):
                if isinstance(inputs, dict):
                    for k, v in inputs.items():
                        inputs[k] = v.to(configs.device, non_blocking=True)
                else:
                    inputs = inputs.to(configs.device, non_blocking=True)
                if isinstance(targets, dict):
                    for k, v in targets.items():
                        targets[k] = v.to(configs.device, non_blocking=True)
                else:
                    targets = targets.to(configs.device, non_blocking=True)
                outputs = model(inputs)
                for meter in meters.values():
                    meter.update(outputs, targets)
        for k, meter in meters.items():
            meters[k] = meter.compute()
        return meters

    ###########
    # Prepare #
    ###########

    if configs.device == 'cuda':
        cudnn.benchmark = True
        if configs.get('deterministic', False):
            cudnn.deterministic = True
            cudnn.benchmark = False
    if ('seed' not in configs) or (configs.seed is None):
        configs.seed = torch.initial_seed() % (2 ** 32 - 1)
    seed = configs.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(configs)

    #####################################################################
    # Initialize DataLoaders, Model, Criterion, LRScheduler & Optimizer #
    #####################################################################

    print(f'\n==> loading dataset "{configs.dataset}"')
    dataset = configs.dataset()
    loaders = {}
    for split in dataset:
        loaders[split] = DataLoader(
            dataset[split], 
            shuffle=(split == 'train'), 
            batch_size=configs.train.batch_size,
            num_workers=configs.data.num_workers, 
            pin_memory=True,
            worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id)
        )

    print(f'\n==> creating model "{configs.model}"')
    model = configs.model()
    if configs.device == 'cuda':
        model = torch.nn.DataParallel(model)
    model = model.to(configs.device)

    # criterion = configs.train.criterion().to(configs.device)

        # 创建损失函数 - 根据配置选择是否使用困难类别增强
    if configs.hard_category_mining:
        # 获取类别数量（假设模型有num_classes属性）
        num_classes = configs.model.num_classes if hasattr(configs.model, 'num_classes') else 13
        criterion = HardCategoryLoss(
            num_classes=num_classes,
            update_freq=configs.hard_category_update_freq
        ).to(configs.device)
    else:
        criterion = configs.train.criterion().to(configs.device)

    optimizer = configs.train.optimizer(model.parameters())

    # 初始化变量
    last_epoch, best_metrics = -1, {m: None for m in configs.train.metrics}
    # if os.path.exists(configs.train.checkpoint_path):

    # 须同时满足：有 cp 和 ignore_checkpoints 为 False
    if (not configs.get('ignore_cp', False)) and os.path.exists(configs.train.checkpoint_path):
        print(f'==> loading checkpoint "{configs.train.checkpoint_path}"')
        checkpoint = torch.load(configs.train.checkpoint_path)
        print(' => loading model')

        # 从检查点字典中移除并返回模型状态，以便后续不再使用
        model.load_state_dict(checkpoint.pop('model'))
        if 'optimizer' in checkpoint and checkpoint['optimizer'] is not None:
            print(' => loading optimizer')
            optimizer.load_state_dict(checkpoint.pop('optimizer'))
        # 获取最后一个 epoch 的编号
            # 如果指定的键不存在，则返回默认值-之前的 epoch
        last_epoch = checkpoint.get('epoch', last_epoch)
        meters = checkpoint.get('meters', {})
        for m in configs.train.metrics:
            best_metrics[m] = meters.get(m + '_best', best_metrics[m])
        del checkpoint

    if 'scheduler' in configs.train and configs.train.scheduler is not None:
        configs.train.scheduler.last_epoch = last_epoch
        print(f'==> creating scheduler "{configs.train.scheduler}"')
        scheduler = configs.train.scheduler(optimizer)
    else:
        scheduler = None

    ############
    # Training #
    ############

    if last_epoch >= configs.train.num_epochs:
        meters = dict()
        for split, loader in loaders.items():
            if split != 'train':
                meters.update(evaluate(model, loader=loader, split=split))
        for k, meter in meters.items():
            print(f'[{k}] = {meter:2f}')
        return

    # 使用 tensorboardX.SummaryWriter 初始化一个记录器，用于记录训练过程中的指标，以便在 TensorBoard 中可视化
    with tensorboardX.SummaryWriter(configs.train.save_path) as writer:
        # 上次中断的地方继续训练
        for current_epoch in range(last_epoch + 1, configs.train.num_epochs):
            # 跟踪训练过程中的全局步骤数
            current_step = current_epoch * len(dataset['train'])

            # train
            print(f'\n==> training epoch {current_epoch}/{configs.train.num_epochs}')
            train(model, loader=loaders['train'], criterion=criterion, optimizer=optimizer, scheduler=scheduler,
                  current_step=current_step, writer=writer)
            current_step += len(dataset['train'])


            # 记录类别权重
            if configs.hard_category_mining and isinstance(criterion, HardCategoryLoss):
                for cls in range(criterion.num_classes):
                    writer.add_scalar(
                        f'class_weights/{cls}', 
                        criterion.class_weights[cls].item(), 
                        current_step
                    )


            # evaluate
            meters = dict()
            for split, loader in loaders.items():
                if split != 'train':
                    meters.update(evaluate(model, loader=loader, split=split))

            # check whether it is the best
            # 检查当前指标是否优于之前的最佳值，并更新
            best = {m: False for m in configs.train.metrics}
            for m in configs.train.metrics:
                if best_metrics[m] is None or best_metrics[m] < meters[m]:
                    best_metrics[m], best[m] = meters[m], True
                meters[m + '_best'] = best_metrics[m]
            # log in tensorboard
            for k, meter in meters.items():
                print(f'[{k}] = {meter:2f}')
                writer.add_scalar(k, meter, current_step)

            # save checkpoint
            # 将当前训练周期的状态保存到 checkpoint 中
            torch.save({
                'epoch': current_epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'meters': meters,
                'configs': configs,
            }, configs.train.checkpoint_path)
            shutil.copyfile(configs.train.checkpoint_path, configs.train.checkpoints_path.format(current_epoch))
            for m in configs.train.metrics:
                if best[m]:
                    shutil.copyfile(configs.train.checkpoint_path, configs.train.best_checkpoint_paths[m])
            if best.get(configs.train.metric, False):
                shutil.copyfile(configs.train.checkpoint_path, configs.train.best_checkpoint_path)
            print(f'[save_path] = {configs.train.save_path}')


if __name__ == '__main__':
    main()
