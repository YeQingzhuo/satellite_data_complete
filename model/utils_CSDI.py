import numpy as np
import torch
# import torch.nn as nn
import datetime
import pickle
from torch.optim import Adam
from tqdm import tqdm
from matplotlib import pyplot as plt


def train(args,test_loader,model, config, train_loader, valid_loader=None, nsample=100, scaler=1, valid_epoch_interval=20, foldername=""):
    optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=1e-6)  # lr=0.001
    if foldername != "":
        output_path = foldername + "/model.pth"

    p1 = int(0.75 * config["epochs"])  # 150
    p2 = int(0.9 * config["epochs"])  # 180
    missing_type = config["missing_type"]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(  # 
        optimizer, milestones=[p1, p2], gamma=0.1
    )

    best_valid_loss = 1e10  # 1010--
    # best_mae = 1e10
    loss_s = []  #  epoch 
    hproportion_s = []  #  epoch 

    hist_proportion = config["hist_proportion"]
    print("\n train is started, and hist_proportion = ", hist_proportion, ",the config.hist_proportion = ", config["hist_proportion"])
    
    for epoch_no in range(config["epochs"]):  # epochs=200,0199200
        loss_sum = 0
        # avg_loss_valid = 0  # python   for
        model.train()
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:  # tqdm， Python 
            for batch_no, train_batch in enumerate(it, start=1):  # pm25，exe_pm25.py,bug # batch_no1，dataset.getitemindex16，train_batch4：observed_data(16,48,35),observed_mask(16,48,35),timepoints(16,48)
                optimizer.zero_grad()  # 

                loss, index = model(train_batch, missing_type, is_train=1)  # 
                loss.backward()  # 
                # nn.utils.clip_grad_norm(model.parameters(), max_norm=5, norm_type=2)  # max_norm=1,3,5,20 。，。
                loss_sum += loss.item()  # ，
                optimizer.step()  # 
                if loss_sum != loss_sum:  # 
                    print("avg_loss is NAN, index = ", index)
                    lss+=1  # catch
                it.set_postfix(
                    ordered_dict={
                        "avg_loss": loss_sum / batch_no,
                        "loss_sum": loss_sum,
                        "batch_no": batch_no,
                        "epoch": epoch_no,
                    },
                    refresh=False,
                )
                if batch_no >= config["itr_per_epoch"]:
                    break

            lr_scheduler.step()  # 

        with open(
                foldername + "/result_nsample" + str(nsample) + ".txt", "a"
            ) as f:
                print("epoch:", epoch_no, file=f)
                print("loss:", loss, file=f)

        evaluate(args, model, test_loader, nsample=args.nsample, scaler=1, foldername=foldername)

    #     if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0:
    #         model.eval()
    #         loss_valid_sum = 0
    #         with torch.no_grad():
    #             with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0) as it:
    #                 for batch_no, valid_batch in enumerate(it, start=1):
    #                     loss, index = model(valid_batch, hist_proportion, is_train=0)
    #                     loss_valid_sum += loss.item()
    #                     if loss_valid_sum != loss_valid_sum:  # 
    #                         print("avg_loss is NAN, and index = ", index)
    #                     it.set_postfix(
    #                         ordered_dict={
    #                             "valid_avg_epoch_loss": loss_valid_sum / batch_no,
    #                             "epoch": epoch_no,
    #                         },
    #                         refresh=False,
    #                     )
    #         if best_valid_loss > loss_valid_sum:
    #             if epoch_no > config["epochs"] * 3 / 4 and config["learn_hist"]:  # 3/4，losshist_proportion
    #                 hist_proportion -= 2.0e-2
    #                 print("\n best loss is updated from ", best_valid_loss / batch_no, " to ", loss_valid_sum / batch_no, ", hist_proportion is down from ", hist_proportion + 2.0e-2, "to", hist_proportion)
    #             print("\n best loss is updated to ", loss_valid_sum / batch_no, " at ", epoch_no)
    #             best_valid_loss = loss_valid_sum
    #         else:
    #             if epoch_no > config["epochs"] * 3 / 4 and config["learn_hist"]:  # 3/4，losshist_proportion
    #                 hist_proportion += 2.0e-2
    #                 print("\n loss is down from ", best_valid_loss / batch_no, " to ", loss_valid_sum / batch_no, ", hist_proportion is up from ", hist_proportion - 1.0e-2, "to", hist_proportion)
    #         loss_s.append(loss_valid_sum / batch_no)
    #         config["hist_proportion"] = hist_proportion
    #         hproportion_s.append(hist_proportion)

    #     if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0 and epoch_no > config["epochs"]*3/4:
    #         mae = 0
    #         mae_total = 0
    #         evalpoints_total = 0
    #         with torch.no_grad():
    #             with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0) as it:
    #                 for batch_no, valid_batch in enumerate(it, start=1):
    #                     output = model.evaluate(valid_batch, hist_proportion, nsample)
    #                     samples, c_target, eval_points, observed_points, observed_time = output  # samples, observed_data, target_mask, observed_mask, observed_tp
    #                     samples = samples.permute(0, 1, 3, 2)  # (B,nsample,L,K)
    #                     c_target = c_target.permute(0, 2, 1)  # (B,L,K)
    #                     eval_points = eval_points.permute(0, 2, 1)
    #                     samples_median = samples.median(dim=1)
    #                     mae_current = (torch.abs((samples_median.values - c_target) * eval_points)) * scaler
    #                     mae_total += mae_current.sum().item()
    #                     evalpoints_total += eval_points.sum().item()
    #                     it.set_postfix(
    #                         ordered_dict={
    #                             "valid_avg_epoch_MAE": mae_total / (evalpoints_total if evalpoints_total > 0 else 1),
    #                             "epoch": epoch_no,
    #                         },
    #                         refresh=False,
    #                     )
    #             mae = mae_total / (evalpoints_total if evalpoints_total > 0 else 1)
    #             if mae < best_mae:
    #                 hist_proportion -= 2.0e-2
    #                 print("\n best mae is updated from ", best_mae, " to ", mae, ", hist_proportion is down from ",
    #                       hist_proportion + 2.0e-2, "to", hist_proportion, "and evalpoints_total = ", evalpoints_total)
    #                 best_mae = mae
    #             else:
    #                 hist_proportion += 2.0e-2
    #                 print("\n mae ", mae, " but best mae is ", best_mae, ", hist_proportion is up from",
    #                       hist_proportion - 2.0e-2, " to ", hist_proportion, "and evalpoints_total = ", evalpoints_total)
    #         config["hist_proportion"] = hist_proportion
    #         hproportion_s.append(hist_proportion)

    # end_train_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # print('end train time:', end_train_time)
    # # painting_loss(config["epochs"], valid_epoch_interval, loss_s)
    # # painting_loss(int(config["epochs"] * 1 / 4), valid_epoch_interval, hproportion_s)
    # if foldername != "":
    #     torch.save(model.state_dict(), output_path)

def evaluate(args, model, test_loader, nsample=100, scaler=1, mean_scaler=0, foldername=""):

    with torch.no_grad():
        model.eval()
        mse_total = 0
        mae_total = 0
        evalpoints_total = 0

        all_target = []
        all_observed_point = []
        all_observed_time = []
        all_evalpoint = []
        all_generated_samples = []
        hist_proportion = args.histproportion
        print("\n evaluate is started, and hist_proportion = ", hist_proportion, ",the args.histproportion = ", args.histproportion)
        with tqdm(test_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch_no, test_batch in enumerate(it, start=1):
                output = model.evaluate(test_batch, hist_proportion, nsample)

                samples, samples_final, c_target, eval_points, observed_points, observed_time = output  # samples, origin_data, target_mask, origin_mask, observed_tp
                # print(f'eval_points: {eval_points}')
                samples = samples.permute(0, 1, 3, 2)  # (B,nsample,L,K)
                samples_final = samples_final.permute(0, 2, 1)
                c_target = c_target.permute(0, 2, 1)  # (B,L,K)
                eval_points = eval_points.permute(0, 2, 1)
                observed_points = observed_points.permute(0, 2, 1)

                # samples_median = samples.median(dim=1)
                all_target.append(c_target)
                all_evalpoint.append(eval_points)
                all_observed_point.append(observed_points)
                all_observed_time.append(observed_time)
                all_generated_samples.append(samples)

                mse_current = (
                    ((samples_final - c_target) * eval_points) ** 2
                ) * (scaler ** 2)
                mae_current = (
                    torch.abs((samples_final - c_target) * eval_points)
                ) * scaler

                mse_total += mse_current.sum().item()
                mae_total += mae_current.sum().item()
                evalpoints_total += eval_points.sum().item()
                print(f'evalpoints_total: {evalpoints_total}')
                it.set_postfix(
                    ordered_dict={
                        "rmse_total": np.sqrt(mse_total / evalpoints_total),
                        "mae_total": mae_total / evalpoints_total,
                        "batch_no": batch_no,
                    },
                    refresh=True,
                )

            with open(
                foldername + "/generated_outputs_nsample" + str(nsample) + ".pk", "wb"
            ) as f:
                all_target = torch.cat(all_target, dim=0)  # observed_data 
                all_evalpoint = torch.cat(all_evalpoint, dim=0)  # target_mask ，10%
                all_observed_point = torch.cat(all_observed_point, dim=0)
                all_observed_time = torch.cat(all_observed_time, dim=0)
                all_generated_samples = torch.cat(all_generated_samples, dim=0)  # id

                pickle.dump(
                    [
                        all_generated_samples,
                        all_target,
                        all_evalpoint,
                        all_observed_point,
                        all_observed_time,
                        scaler,  # =1
                        mean_scaler,  # =0
                    ],
                    f,
                )

            CRPS = calc_quantile_CRPS(
                all_target, all_generated_samples, all_evalpoint, mean_scaler, scaler
            )
            CRPS_sum = calc_quantile_CRPS_sum(
                all_target, all_generated_samples, all_evalpoint, mean_scaler, scaler
            )

            # with open(
            #     foldername + "/result_nsample" + str(nsample) + ".pk", "wb"
            # ) as f:
            #     pickle.dump(
            #         [
            #             np.sqrt(mse_total / evalpoints_total),
            #             mae_total / evalpoints_total,
            #             CRPS,
            #         ],
            #         f,
            #     )
            #     print("RMSE:", np.sqrt(mse_total / evalpoints_total))
            #     print("MAE:", mae_total / evalpoints_total)
            #     print("CRPS:", CRPS)
            #     print("CRPS_sum:", CRPS_sum)

            RMSE = np.sqrt(mse_total / evalpoints_total)
            MAE = mae_total / evalpoints_total
            with open(
                foldername + "/result_nsample" + str(nsample) + ".txt", "a"
            ) as f:
                print(args)
                print(args, file=f)
                print("testmissingratio:", args.testmissingratio, file=f)
                print("RMSE:", RMSE, file=f)
                print("MAE:", MAE, file=f)
                print("CRPS:", CRPS, file=f)
                print("CRPS_sum:", CRPS_sum, file=f)
                print("histproportion:", args.histproportion, file=f)
                print('\n',file=f)


            with open(
                    "./save/" + args.dataset + "_" + str(args.testmissingratio) + "_" + datetime.datetime.now().strftime("%Y%m%d") + ".txt", "a"
            ) as f:
                print(args)
                print("{}\t{}\t{}\t{}\t{}\t{}".format(args.epochs, args.matchingtimes, args.histproportion, "%.4f" % RMSE, "%.4f" % MAE, "%.4f" % CRPS), file=f)

def train_add_history(args,test_loader,model, config, train_loader, valid_loader=None, nsample=100, scaler=1, valid_epoch_interval=20, foldername=""):
    optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=1e-6)  # lr=0.001
    if foldername != "":
        output_path = foldername + "/model.pth"

    p1 = int(0.75 * config["epochs"])  # 150
    p2 = int(0.9 * config["epochs"])  # 180
    missing_type = config["missing_type"]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(  # 
        optimizer, milestones=[p1, p2], gamma=0.1
    )

    best_valid_loss = 1e10  # 1010--
    # best_mae = 1e10
    loss_s = []  #  epoch 
    hproportion_s = []  #  epoch 

    hist_proportion = config["hist_proportion"]
    print("\n train is started, and hist_proportion = ", hist_proportion, ",the config.hist_proportion = ", config["hist_proportion"])
    
    for epoch_no in range(config["epochs"]):  # epochs=200,0199200
        loss_sum = 0
        # avg_loss_valid = 0  # python   for
        model.train()
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:  # tqdm， Python 
            for batch_no, train_batch in enumerate(it, start=1):  # pm25，exe_pm25.py,bug # batch_no1，dataset.getitemindex16，train_batch4：observed_data(16,48,35),observed_mask(16,48,35),timepoints(16,48)
                optimizer.zero_grad()  # 

                loss, index = model(train_batch, missing_type, is_train=1)  # 
                loss.backward()  # 
                # nn.utils.clip_grad_norm(model.parameters(), max_norm=5, norm_type=2)  # max_norm=1,3,5,20 。，。
                loss_sum += loss.item()  # ，
                optimizer.step()  # 
                if loss_sum != loss_sum:  # 
                    print("avg_loss is NAN, index = ", index)
                    lss+=1  # catch
                it.set_postfix(
                    ordered_dict={
                        "avg_loss": loss_sum / batch_no,
                        "loss_sum": loss_sum,
                        "batch_no": batch_no,
                        "epoch": epoch_no,
                    },
                    refresh=False,
                )
                if batch_no >= config["itr_per_epoch"]:
                    break

            lr_scheduler.step()  # 

        with open(
                foldername + "/result_nsample" + str(nsample) + ".txt", "a"
            ) as f:
                print("epoch:", epoch_no, file=f)
                print("loss:", loss, file=f)

        evaluate(args, model, test_loader, nsample=args.nsample, scaler=1, foldername=foldername)

    


def painting_loss(epochs, valid_epoch_interval, loss_s):  # 
    # ，
    # plt.subplot(1, 2, 1)
    # plt.plot(range(0, epochs), acc_s)
    # plt.xlabel('epoch')
    # plt.ylabel('accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(range(0, epochs, valid_epoch_interval), loss_s)
    plt.xlabel('epoch')
    plt.ylabel('loss')

    plt.show()  # 
    print("Done!")  # 

def quantile_loss(target, forecast, q: float, eval_points) -> float:
    return 2 * torch.sum(
        torch.abs((forecast - target) * eval_points * ((target <= forecast) * 1.0 - q))
    )

def calc_denominator(target, eval_points):
    return torch.sum(torch.abs(target * eval_points))

def calc_quantile_CRPS(target, forecast, eval_points, mean_scaler, scaler):

    target = target * scaler + mean_scaler
    forecast = forecast * scaler + mean_scaler

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = calc_denominator(target, eval_points)  #  
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = []
        for j in range(len(forecast)):
            q_pred.append(torch.quantile(forecast[j : j + 1], quantiles[i], dim=1))
        q_pred = torch.cat(q_pred, 0)
        q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
        CRPS += q_loss / denom
    return CRPS.item() / len(quantiles)

def calc_quantile_CRPS_sum(target, forecast, eval_points, mean_scaler, scaler):

    eval_points = eval_points.mean(-1)  # 
    target = target * scaler + mean_scaler
    target = target.sum(-1)  # observed_data
    forecast = forecast * scaler + mean_scaler

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = calc_denominator(target, eval_points)
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = torch.quantile(forecast.sum(-1),quantiles[i],dim=1)
        q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
        CRPS += q_loss / denom
    return CRPS.item() / len(quantiles)


# 
def calculate_er(pred, true):
    return torch.sum(pred - true)

def calculate_mae(pred, true):
    return torch.mean(torch.abs(pred - true))

def calculate_mse(pred, true):
    return torch.mean((pred - true) ** 2)

def calculate_rse(pred, true):
    return torch.sum((pred - true) ** 2) / torch.sum((true - torch.mean(true)) ** 2)

def calculate_rmse(pred, true):
    return torch.sqrt(calculate_mse(pred, true))

def calculate_mape(pred, true):
    return torch.mean(torch.abs((pred - true) / true)) * 100

def calculate_mspe(pred, true):
    return torch.mean(((pred - true) / true) ** 2) * 100