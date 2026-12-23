"""Ways to combine several OTiS ECG encoders (e.g. pretrained with CLIP on different modalities).

All models take `modality_paths`, a dict {name: checkpoint path or None}, with any number of entries.
Each path is loaded as one OTiS ECG encoder (None -> the plain OTiS pretrained weights), and every
model maps an ECG (B, 12, 5000) to task logits (B, num_tasks).

- PredictionMeanModel: one classifier per encoder; the per-encoder logits are averaged per instance.
- FeatureMeanModel:    the encoders' pooled features are averaged, then one shared classifier.
- FeatureConcatModel:  the encoders' pooled features are concatenated, then one classifier.
- TokenAttentionModel: one learned query attends over the patch tokens of all encoders, then one classifier.
- WeightMergeModel:    the encoders' weights are merged into one encoder, then one classifier.
- TaskArithmeticModel, TIESModel, RegMeanModel: published weight merging without task labels. The encoders are
                       merged once, when the model is built, and only the classifier trains.
- SingleEncoderModel:  baseline: only the encoder selected by the `modality` key, then one classifier.

Except in TokenAttentionModel, the merged feature is the pooled OTiS embedding the encoders were trained
with. Pooling (normed CLS token, or patch-token mean + fc_norm in older encoders) and attention sink are
detected per checkpoint.
"""
from multimodal_merge.models.feature_concat import FeatureConcatModel
from multimodal_merge.models.feature_mean import FeatureMeanModel
from multimodal_merge.models.prediction_mean import PredictionMeanModel
from multimodal_merge.models.regmean import RegMeanModel
from multimodal_merge.models.single import SingleEncoderModel
from multimodal_merge.models.task_arithmetic import TaskArithmeticModel
from multimodal_merge.models.ties import TIESModel
from multimodal_merge.models.token_attention import TokenAttentionModel
from multimodal_merge.models.weight_merge import WeightMergeModel
from multimodal_merge.models.otis_loading import load_otis

MERGE_MODELS = {
    'prediction_mean': PredictionMeanModel,
    'feature_mean': FeatureMeanModel,
    'feature_concat': FeatureConcatModel,
    'token_attention': TokenAttentionModel,
    'weight_merge': WeightMergeModel,
    'task_arithmetic': TaskArithmeticModel,
    'ties': TIESModel,
    'regmean': RegMeanModel,
    'single': SingleEncoderModel,
}

__all__ = ['MERGE_MODELS', 'load_otis'] + [model.__name__ for model in MERGE_MODELS.values()]
