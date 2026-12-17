# Praxis-1 ViFailback（双腕Piper）デプロイ

Runwayの公開モデル `praxis-1-yam` を、ViFailbackの成功エピソードでLoRA微調整したチェックポイント（step 1280）を、
CobotMagic実機でEEF/IK方式により動かすための手順と前提です。

## 構成

```text
3台のRGB + 左右 /puppet/end_pose_* + /puppet/joint_*
  → ros_bridge_node（eef_absolute）
  → ZeroMQ REQ/REP tcp://127.0.0.1:5558
  → policy_server_praxis_piper（Praxis環境）
      ・各腕ベース座標EEF → YAMリグ座標（下記）、画像を16:10に中央クロップ
      ・PraxisPipeline のbimanualセッションを1ステップ実行（文脈なし、21行 @15Hz）
      ・リグ座標のコマンド → 各腕ベース座標 xyz + extrinsic xyz Euler + 実機グリッパー値
  → ブリッジの微分IK → /master/joint_left, /master/joint_right
```

| 項目 | 場所 |
| --- | --- |
| ポリシーサーバー | `cobotmagic_deployment/servers/policy_server_praxis_piper.py` |
| 座標・画像・グリッパー変換 | `cobotmagic_deployment/common/praxis_piper.py` |
| 設定 | `cobotmagic_deployment/configs/config_praxis_piper.yaml` |
| 起動 | `scripts/serve_praxis_piper.sh` |
| 環境構築 | `scripts/setup_praxis_piper.sh`（記録: `scripts/praxis_piper_requirements.lock`） |
| LoRAマージ | `cobotmagic_deployment/tools/merge_praxis_lora.py` |
| ZMQスモークテスト | `cobotmagic_deployment/tools/smoke_praxis_piper.py` |
| テスト | `tests/test_praxis_piper.py` |

## 重みとコード

| 内容 | パス |
| --- | --- |
| Praxis参照実装 `runwayml/praxis-1-oss`（commit `2042edf`） | `/workspace/project/praxis-1-oss` |
| Praxis環境（Python 3.12、torch 2.13.0+cu130、cuDNN 9.24、causal-conv1d 1.6.1、flash-linear-attention 0.5.0） | `/workspace/project/praxis-1-oss/.venv` |
| ベース `praxis-1-yam` | `/workspace/dataset/checkpoints/praxis-1-yam` |
| LoRAアダプタ（rank 16、alpha 32、expert + backbone attention out_proj） | `/workspace/dataset/checkpoints/praxis-1-yam_lora_vifailback_step001280` |
| **マージ済みモデル（サーバーが読む）** | `/workspace/dataset/checkpoints/praxis-1-yam_vifailback_step001280_merged`（51 GB） |
| Wan2.2 VAE、Qwen3.5-2B | `/workspace/dataset/checkpoints/praxis_deps` |

学習側の統合モデル（`<学習出力>/run/step-001280/model`）はこのマシンにないため、アダプタから作り直した。
`merge_praxis_lora.py` は学習コードの保存処理と同じ `praxis.train.lora.merged_state_dict`
（fp32で加算して重みのdtypeに丸める）を使う。同じbf16アダプタとベースから作るので、学習時の保存とビット単位で同じになる。
確認済みの点：SHA256SUMSの一致、configがベースと同一、LoRA対象100モジュールがマージ式と完全一致、それ以外のテンソルは無変更。

### 環境の注意

- コンテナにはgcc 9とCUDA 12.1しかないため、torch cu130向けの `causal-conv1d` をそのままビルドできない。
  `setup_praxis_piper.sh` は次の2つを用意してビルドする。
  - pip版nvcc 13.0とCCCLを、venv内の `nvidia/cu13`（torch同梱のCUDAヘッダー・ライブラリと同じ場所）に追加する。
  - conda-forgeのgcc 13を `/workspace/.toolchains/gcc13` に入れる。
- RTX PRO 6000 Blackwell（SM120）では、チェックポイント指定のflash attentionがpraxis側で自動的にTritonへフォールバックする。
  そのため `flash-attn-4` は入れていない。
- コンパイル済みカーネルは `PRAXIS_CACHE_DIR=/workspace/.cache/praxis` に保存し、2回目以降の起動を速くする。
- praxisのCPU単体テスト（`tests/serve` とsim系を除く）は1023件成功。失敗は `test_train_objective.py::test_decoder_block_call_runs_its_modulation` の1件のみで、
  原因は学習用目的関数のCPU Inductorコンパイル（`cpp_micro_gemm` のCPU命令セットのassert）。推論には関係しない。

## 学習データとの対応（`common/praxis_piper.py`）

微調整データ `/workspace/dataset/vifailback_succ_praxis15_20261204` は、学習側の
`ft/vfb/convert_vfb.py` / `vfb_map.py` で作られている（このマシンにはない）。
変換規則は、変換済みデータと元データ `vifailback_lerobot_eef_clean` を照合して復元した。

- 姿勢：`rig_xyz = piper_xyz + R @ [0, 0, 0.117] + mount`。回転はそのまま。
  mountは左 `(0.300, +0.300, 0.361)`、右 `(0.300, -0.300, 0.361)`。
  3エピソードで位置の最大残差は約4 mm、回転の残差は1°未満（`tests/test_praxis_piper.py` で再検証）。
- グリッパー：リグ値 = `1 - 開度 / 0.0992`（0が全開、1が全閉）。開度はViFailbackの `observation.state` の値。
  実機の開度はOpenWAMと同じく、全閉0〜全開0.06558をViFailbackの0〜0.0992に線形で対応させる。
- proprioのグリッパーは実測値。そのため `ros.policy_gripper_input.mode: measured` にする（サーバー側で検査）。
- 画像：学習時のcanvasは、640×480を416×312にリサイズして中央256行を切り出したもの（元動画との差は平均0.2階調）。
  サーバーは640×480を中央の640×400（16:10）に切り出してPraxis標準のfit規則に渡す。結果は同じ画素になる。
  カメラの順は正面→`image.exterior`、左手首→`wrist_left`、右手首→`wrist_right`。
- ViFailbackのPiper EEFとCobotMagicの `/puppet/end_pose_*` が同じ各腕ベース座標であることは、
  OpenWAM ViFailbackデプロイと同じ前提に置いている。
- タスク文はテキストエンコーダーへそのまま渡る。学習時の文言（`meta.json` の `prompt`、末尾にピリオドなし）に合わせる。

## 推論設定

- サンプラーは上流の `configs/serve_yam.yaml` に合わせる：2 Euler steps、`t_shift 1.0`、CFGなし、`window_joint`。
- 文脈は使わない（`max_context_chunks: 0`）。Praxisの観測文脈には、実行したチャンクのフレームスタック（24フレーム）が要る。
  一方、ブリッジは1リクエストにつき1フレームしか送らない。毎回depth 0の窓になり、21行（1.4秒分 @15Hz）を返す。
- 新しいブリッジプロセス（`client_pid`）または `episode_start` でセッションを作り直す。チャンクkのseedは `seed + k`。
- ブリッジは `rate_hz: 15`（学習時の周期）、`open_loop_steps: 21`、`when_live_chunk: wait`（同期）。
  推論中はロボットが止まる。`rate_hz` を下げると、同じ目標をゆっくり再生する。
- グリッパーはブリッジのヒステリシスで2値化する。初期値は閉0.20、開0.30（正規化開度）。実機ログを見て調整する。
- 初期姿勢はViFailback成功エピソードの開始関節角の中央値（269エピソード）。**この実機ではまだ確認していない。**
  OpenWAMの初期姿勢（ほぼ関節角0）は学習時の開始姿勢から外れるため、YAMLにコメントで残すだけにしている。

## 起動

```bash
# 0) 初回のみ（作成済み。再構築するときだけ実行）
bash scripts/setup_praxis_piper.sh

# 1) モデルなしでの確認
bash scripts/serve_praxis_piper.sh --mock --startup-test
/workspace/project/praxis-1-oss/.venv/bin/python -m pytest tests/test_praxis_piper.py -q

# 2) 実モデル：80 GB前後空いたGPUを1枚選ぶ（nvidia-smiで確認）
bash scripts/serve_praxis_piper.sh --startup-test --device cuda:N   # 1回推論して終了
bash scripts/serve_praxis_piper.sh --device cuda:N                   # READYまで待つ

# 3) ロボットなしで疎通・学習データでの誤差を確認（別ターミナル）
/workspace/project/praxis-1-oss/.venv/bin/python -m cobotmagic_deployment.tools.smoke_praxis_piper --requests 2
/workspace/project/praxis-1-oss/.venv/bin/python -m cobotmagic_deployment.tools.smoke_praxis_piper --episode 921 --frame 60

# 4) ROSブリッジ（実機が動く。非常停止を手元に）
source /opt/ros/noetic/setup.bash
conda activate aloha
source scripts/env_openwam_piper.sh
python -m cobotmagic_deployment.bridges.ros_bridge_node \
  --config cobotmagic_deployment/configs/config_praxis_piper.yaml
```

## 未確認事項（実機・GPUでの確認が必要）

1. 実モデルでの推論。準備時点ではGPU 4枚とも他のジョブで埋まっていて、80 GBを確保できなかった。
   手順2と3で、推論時間、出力の範囲、学習エピソードでの誤差を確認する。
2. 初期姿勢（ViFailbackの開始姿勢の中央値）への移動が、この実機で安全か。
3. グリッパーのヒステリシスのしきい値。
4. 15 Hzでの微分IKの追従（`eef_ik.differential` の速度・加速度上限はOpenWAMの値のまま）。
