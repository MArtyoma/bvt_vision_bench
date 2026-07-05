"""Реестр torchvision-детекторов: build_torchvision(name, num_classes_bg).

Все модели берутся с предобученными COCO-весами (fine-tune, не с нуля):
backbone + FPN сохраняются, головы классификации заменяются под наши классы
(num_classes_bg = число классов + 1 фон).

Поддержаны: faster_rcnn, retinanet, ssdlite.
YOLO-семейство обучается своим API (см. src/training/train_yolo.py),
DETR — через transformers (см. src/training/train_detr.py).
"""
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_torchvision(name, num_classes_bg):
    """Вернуть torchvision-детектор с COCO-весами и головой под num_classes_bg."""
    if name == "faster_rcnn":
        m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
        in_feat = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes_bg)
        return m

    if name == "retinanet":
        from functools import partial

        import torch
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead
        m = torchvision.models.detection.retinanet_resnet50_fpn(weights="DEFAULT")
        in_feat = m.backbone.out_channels
        n_anchors = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(
            in_feat, n_anchors, num_classes_bg,
            norm_layer=partial(torch.nn.GroupNorm, 32),
        )
        return m

    if name == "ssdlite":
        from functools import partial

        import torch
        from torchvision.models.detection import _utils as det_utils
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
        m = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights="DEFAULT")
        # число каналов каждой фич-карты бэкбона = вход головы (надёжный способ)
        in_channels = det_utils.retrieve_out_channels(m.backbone, (320, 320))
        n_anchors = m.anchor_generator.num_anchors_per_location()
        m.head.classification_head = SSDLiteClassificationHead(
            in_channels, n_anchors, num_classes_bg,
            norm_layer=partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03),
        )
        return m

    raise ValueError(f"Неизвестная модель torchvision: {name} "
                     "(faster_rcnn | retinanet | ssdlite)")


TORCHVISION_MODELS = ("faster_rcnn", "retinanet", "ssdlite")
