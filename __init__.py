# v3.1 shared nodes
from .sort_batch_by_segs import SortBatchBySegsBBox_mdsoya
from .character_identifier import IdentifyCharacters_mdsoya
from .mask_bitwise import MaskBitwiseAnd_mdsoya
from .merge_segs import MergeSegs_mdsoya
from .mask_proportional_expand import MaskProportionalExpand_mdsoya
from .mask_shape_expand import MaskShapeExpand_mdsoya
from .align_segs_to_mask import AlignSegsToMaskBatch_mdsoya
from .load_images_from_path import LoadImagesFromPath_mdsoya
from .filter_and_assign_characters import FilterAndAssignCharacters_mdsoya
from .filter_closed_eyes import FilterClosedEyes_mdsoya
from .conditional_lora_loader import ConditionalLoraLoader_mdsoya
from .segs_area import SegsAreaInfo_mdsoya
from .conditional_image_segs_switch import ConditionalImageSegsSwitch_mdsoya
from .detailer_distributor_starter import DetailerDistributorStarter_mdsoya
from .detailer_distributor_pipe import DetailerDistributorPipe_mdsoya
from .soya_batch_detailer import SoyaBatchDetailer_mdsoya
from .mask_and_segs_bbox import MaskAndSegsBBox_mdsoya
from .segs_label_transfer import SegsLabelTransfer_mdsoya
from .soya_color_adjust_config import SoyaColorAdjustConfig_mdsoya
from .soya_pose_json_converter import SoyaPoseJsonConverter_mdsoya
from .soya_string_to_float import SoyaStringToFloat_mdsoya
from .soya_face_detailer_toggle import SoyaFaceDetailerToggle_mdsoya
from .soya_face_detailer_toggle_v2 import SoyaFaceDetailerToggleV2_mdsoya
from .soya_hand_detailer_toggle import SoyaHandDetailerToggle_mdsoya
from .soya_simple_eye_collector import SoyaSimpleEyeCollector_mdsoya
from .soya_seg_model_provider import SoyaSegModelProvider_mdsoya
from .soya_faceid_model_switch import SoyaFaceIDModelSwitch_mdsoya
from .soya_passthrough import SoyaPassthrough_mdsoya
from .soya_model_patcher_refresh import SoyaModelPatcherRefresh_mdsoya
from .soya_stable_model_reuse import SoyaStableModelPatcherReuse_mdsoya
from .soya_image_diagnostic import (
    SoyaDiagnosticConditioningProbe_mdsoya,
    SoyaDiagnosticImageProbe_mdsoya,
    SoyaDiagnosticLatentProbe_mdsoya,
    SoyaDiagnosticModelProbe_mdsoya,
    SoyaDiagnosticStableModelReuse_mdsoya,
)
from .soya_ipadapter_patch_cleaner import SoyaIPAdapterPatchCleaner_mdsoya
from .soya_hiresfix_toggle import SoyaHiresfixToggle_mdsoya
from .soya_upscale_toggle import SoyaUpscaleToggle_mdsoya
from .soya_controlnet_toggle import SoyaControlNetToggle_mdsoya
from .soya_resize_toggle import SoyaResizeToggle_mdsoya
from .soya_ref_image_loader import SoyaRefImageLoader_mdsoya
from .soya_text_sender import SoyaTextSender_mdsoya
from .soya_float_to_int import SoyaFloatToInt_mdsoya
from .soya_multiply import SoyaMultiply_mdsoya
from .soya_strip_extension import SoyaStripExtension_mdsoya
from .soya_short_side import SoyaShortSide_mdsoya
from .soya_to_string import SoyaToString_mdsoya
from .soya_wd14_tagger import SoyaWD14Tagger_mdsoya, register_memory_cleanup
from .soya_anima_tagger import SoyaAnimaTagger_mdsoya, register_anima_tagger_memory_cleanup
from .soya_ipadapter_embed_cache import SoyaIPAdapterEmbedCache_mdsoya
from .soya_ipadapter_embeds_toggle import SoyaIPAdapterEmbedsToggle_mdsoya
from .soya_face_embed_cache import SoyaFaceEmbedCache_mdsoya
from .soya_weighted_combine_embeds import SoyaWeightedCombineEmbeds_mdsoya
from .soya_ipadapter_weight_calc import SoyaIPAdapterWeightCalc_mdsoya
from .soya_batch_lora_loader import SoyaBatchLoraLoader_mdsoya
from .soya_scale_by import SoyaScaleBy_mdsoya
from .soya_filter_images_by_name import FilterImagesByName_mdsoya
from .soya_optional_image_by_name import SoyaOptionalImageByName_mdsoya
from .soya_detect_and_crop import SoyaDetectAndCrop_mdsoya
from .soya_clip_embed_saver import SoyaClipEmbedSaver_mdsoya
from .soya_face_embed_cache_v2 import SoyaFaceEmbedCacheV2_mdsoya
from .soya_path_resolver import SoyaPathResolver_mdsoya
from .soya_ipa_patch_config import SoyaIPAPatchConfig_mdsoya
from .soya_ipa_patch_maker import SoyaIPAPatchMaker_mdsoya
from .soya_hiresfix_spectrum_toggle import SoyaHiresfixSpectrumToggle_mdsoya
from .soya_ipa_apply_face_patches import SoyaIPAApplyFacePatches_mdsoya
from .soya_hiresfix_dd_toggle import SoyaHiresfixDDToggle_mdsoya
from .soya_eye_state_detector import SoyaEyeStateDetector_mdsoya
from .soya_eye_tag_override import SoyaEyeTagOverride_mdsoya
from .soya_char_lora_face_detailer import SoyaCharLoraFaceDetailer_mdsoya
from .soya_apply_mask import SoyaApplyMask_mdsoya
from .soya_char_lora_eye_detailer import SoyaCharLoraEyeDetailer_mdsoya
from .soya_prompt_parser import SoyaPromptParser_mdsoya
from .soya_asset_v2_prompt_parser import SoyaAssetV2PromptParser_mdsoya
from .soya_qwen_edit_prompt_parser import SoyaQwenEditPromptParser_mdsoya
from .soya_qwen_edit_conditioning import SoyaQwenEditConditioning_mdsoya
from .soya_minimax_h3_ref2image import SoyaMiniMaxH3ReferenceToImage_mdsoya
from .soya_anima_lllite import SoyaAnimaLLLiteApply_mdsoya
from .soya_first_sampler import (
    SoyaFirstSampler_mdsoya,
    SoyaSpectrumModGuidanceOptions_mdsoya,
)

# main-only nodes (for 배포예정_삽화_V3 + ray scheduler)
from .soya_process_divider import SoyaProcessDivider_mdsoya
from .soya_process_collector import SoyaProcessCollector_mdsoya
from .soya_color_adjust import SoyaColorAdjust_mdsoya
from .soya_mask_range_adjust import SoyaMaskRangeAdjust_mdsoya
from .soya_mask_brightness import SoyaMaskBrightness_mdsoya
from .execution_timer import TimeStart_mdsoya, TimeEnd_mdsoya

NODE_CLASS_MAPPINGS = {
    # v3.1 shared
    "SortBatchBySegsBBox_mdsoya": SortBatchBySegsBBox_mdsoya,
    "IdentifyCharacters_mdsoya": IdentifyCharacters_mdsoya,
    "MaskBitwiseAnd_mdsoya": MaskBitwiseAnd_mdsoya,
    "MergeSegs_mdsoya": MergeSegs_mdsoya,
    "MaskProportionalExpand_mdsoya": MaskProportionalExpand_mdsoya,
    "MaskShapeExpand_mdsoya": MaskShapeExpand_mdsoya,
    "AlignSegsToMaskBatch_mdsoya": AlignSegsToMaskBatch_mdsoya,
    "LoadImagesFromPath_mdsoya": LoadImagesFromPath_mdsoya,
    "FilterAndAssignCharacters_mdsoya": FilterAndAssignCharacters_mdsoya,
    "FilterClosedEyes_mdsoya": FilterClosedEyes_mdsoya,
    "ConditionalLoraLoader_mdsoya": ConditionalLoraLoader_mdsoya,
    "SegsAreaInfo_mdsoya": SegsAreaInfo_mdsoya,
    "ConditionalImageSegsSwitch_mdsoya": ConditionalImageSegsSwitch_mdsoya,
    "DetailerDistributorStarter_mdsoya": DetailerDistributorStarter_mdsoya,
    "DetailerDistributorPipe_mdsoya": DetailerDistributorPipe_mdsoya,
    "SoyaBatchDetailer_mdsoya": SoyaBatchDetailer_mdsoya,
    "MaskAndSegsBBox_mdsoya": MaskAndSegsBBox_mdsoya,
    "SegsLabelTransfer_mdsoya": SegsLabelTransfer_mdsoya,
    "SoyaColorAdjustConfig_mdsoya": SoyaColorAdjustConfig_mdsoya,
    "SoyaPoseJsonConverter_mdsoya": SoyaPoseJsonConverter_mdsoya,
    "SoyaStringToFloat_mdsoya": SoyaStringToFloat_mdsoya,
    "SoyaFaceDetailerToggle_mdsoya": SoyaFaceDetailerToggle_mdsoya,
    "SoyaFaceDetailerToggleV2_mdsoya": SoyaFaceDetailerToggleV2_mdsoya,
    "SoyaHandDetailerToggle_mdsoya": SoyaHandDetailerToggle_mdsoya,
    "SoyaSimpleEyeCollector_mdsoya": SoyaSimpleEyeCollector_mdsoya,
    "SoyaSegModelProvider_mdsoya": SoyaSegModelProvider_mdsoya,
    "SoyaFaceIDModelSwitch_mdsoya": SoyaFaceIDModelSwitch_mdsoya,
    "SoyaPassthrough_mdsoya": SoyaPassthrough_mdsoya,
    "SoyaModelPatcherRefresh_mdsoya": SoyaModelPatcherRefresh_mdsoya,
    "SoyaStableModelPatcherReuse_mdsoya": SoyaStableModelPatcherReuse_mdsoya,
    "SoyaDiagnosticStableModelReuse_mdsoya": SoyaDiagnosticStableModelReuse_mdsoya,
    "SoyaDiagnosticModelProbe_mdsoya": SoyaDiagnosticModelProbe_mdsoya,
    "SoyaDiagnosticConditioningProbe_mdsoya": SoyaDiagnosticConditioningProbe_mdsoya,
    "SoyaDiagnosticLatentProbe_mdsoya": SoyaDiagnosticLatentProbe_mdsoya,
    "SoyaDiagnosticImageProbe_mdsoya": SoyaDiagnosticImageProbe_mdsoya,
    "SoyaIPAdapterPatchCleaner_mdsoya": SoyaIPAdapterPatchCleaner_mdsoya,
    "SoyaHiresfixToggle_mdsoya": SoyaHiresfixToggle_mdsoya,
    "SoyaUpscaleToggle_mdsoya": SoyaUpscaleToggle_mdsoya,
    "SoyaControlNetToggle_mdsoya": SoyaControlNetToggle_mdsoya,
    "SoyaResizeToggle_mdsoya": SoyaResizeToggle_mdsoya,
    "SoyaRefImageLoader_mdsoya": SoyaRefImageLoader_mdsoya,
    "SoyaTextSender_mdsoya": SoyaTextSender_mdsoya,
    "SoyaFloatToInt_mdsoya": SoyaFloatToInt_mdsoya,
    "SoyaMultiply_mdsoya": SoyaMultiply_mdsoya,
    "SoyaStripExtension_mdsoya": SoyaStripExtension_mdsoya,
    "SoyaShortSide_mdsoya": SoyaShortSide_mdsoya,
    "SoyaToString_mdsoya": SoyaToString_mdsoya,
    "SoyaWD14Tagger_mdsoya": SoyaWD14Tagger_mdsoya,
    "SoyaAnimaTagger_mdsoya": SoyaAnimaTagger_mdsoya,
    "SoyaIPAdapterEmbedCache_mdsoya": SoyaIPAdapterEmbedCache_mdsoya,
    "SoyaIPAdapterEmbedsToggle_mdsoya": SoyaIPAdapterEmbedsToggle_mdsoya,
    "SoyaFaceEmbedCache_mdsoya": SoyaFaceEmbedCache_mdsoya,
    "SoyaWeightedCombineEmbeds_mdsoya": SoyaWeightedCombineEmbeds_mdsoya,
    "SoyaIPAdapterWeightCalc_mdsoya": SoyaIPAdapterWeightCalc_mdsoya,
    "SoyaBatchLoraLoader_mdsoya": SoyaBatchLoraLoader_mdsoya,
    "SoyaScaleBy_mdsoya": SoyaScaleBy_mdsoya,
    "FilterImagesByName_mdsoya": FilterImagesByName_mdsoya,
    "SoyaOptionalImageByName_mdsoya": SoyaOptionalImageByName_mdsoya,
    "SoyaDetectAndCrop_mdsoya": SoyaDetectAndCrop_mdsoya,
    "SoyaClipEmbedSaver_mdsoya": SoyaClipEmbedSaver_mdsoya,
    "SoyaFaceEmbedCacheV2_mdsoya": SoyaFaceEmbedCacheV2_mdsoya,
    "SoyaPathResolver_mdsoya": SoyaPathResolver_mdsoya,
    "SoyaIPAPatchConfig_mdsoya": SoyaIPAPatchConfig_mdsoya,
    "SoyaIPAPatchMaker_mdsoya": SoyaIPAPatchMaker_mdsoya,
    "SoyaHiresfixSpectrumToggle_mdsoya": SoyaHiresfixSpectrumToggle_mdsoya,
    "SoyaIPAApplyFacePatches_mdsoya": SoyaIPAApplyFacePatches_mdsoya,
    "SoyaHiresfixDDToggle_mdsoya": SoyaHiresfixDDToggle_mdsoya,
    "SoyaEyeStateDetector_mdsoya": SoyaEyeStateDetector_mdsoya,
    "SoyaEyeTagOverride_mdsoya": SoyaEyeTagOverride_mdsoya,
    "SoyaCharLoraFaceDetailer_mdsoya": SoyaCharLoraFaceDetailer_mdsoya,
    "SoyaApplyMask_mdsoya": SoyaApplyMask_mdsoya,
    "SoyaCharLoraEyeDetailer_mdsoya": SoyaCharLoraEyeDetailer_mdsoya,
    "SoyaPromptParser_mdsoya": SoyaPromptParser_mdsoya,
    "SoyaAssetV2PromptParser_mdsoya": SoyaAssetV2PromptParser_mdsoya,
    "SoyaQwenEditPromptParser_mdsoya": SoyaQwenEditPromptParser_mdsoya,
    "SoyaQwenEditConditioning_mdsoya": SoyaQwenEditConditioning_mdsoya,
    "SoyaMiniMaxH3ReferenceToImage_mdsoya": SoyaMiniMaxH3ReferenceToImage_mdsoya,
    "SoyaAnimaLLLiteApply_mdsoya": SoyaAnimaLLLiteApply_mdsoya,
    "SoyaFirstSampler_mdsoya": SoyaFirstSampler_mdsoya,
    "SoyaSpectrumModGuidanceOptions_mdsoya": SoyaSpectrumModGuidanceOptions_mdsoya,
    # main-only (V3 + ray)
    "SoyaProcessDivider_mdsoya": SoyaProcessDivider_mdsoya,
    "SoyaProcessCollector_mdsoya": SoyaProcessCollector_mdsoya,
    "SoyaColorAdjust_mdsoya": SoyaColorAdjust_mdsoya,
    "SoyaMaskRangeAdjust_mdsoya": SoyaMaskRangeAdjust_mdsoya,
    "SoyaMaskBrightness_mdsoya": SoyaMaskBrightness_mdsoya,
    "TimeStart_mdsoya": TimeStart_mdsoya,
    "TimeEnd_mdsoya": TimeEnd_mdsoya,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    # v3.1 shared
    "SortBatchBySegsBBox_mdsoya": "Sort Batch by Segs BBox (Soya)",
    "IdentifyCharacters_mdsoya": "Identify Characters (Soya)",
    "MaskBitwiseAnd_mdsoya": "Mask Bitwise And (Soya)",
    "MergeSegs_mdsoya": "Merge Segs (Soya)",
    "MaskProportionalExpand_mdsoya": "Mask Proportional Expand (Soya)",
    "MaskShapeExpand_mdsoya": "Mask Shape Expand (Soya)",
    "AlignSegsToMaskBatch_mdsoya": "Align Segs to Mask Batch (Soya)",
    "LoadImagesFromPath_mdsoya": "Load Images From Path (Soya)",
    "FilterAndAssignCharacters_mdsoya": "Filter & Assign Characters (Soya)",
    "FilterClosedEyes_mdsoya": "Filter Closed Eyes (Soya)",
    "ConditionalLoraLoader_mdsoya": "Conditional LoRA Loader (Soya)",
    "SegsAreaInfo_mdsoya": "SEGS Area Info (Soya)",
    "ConditionalImageSegsSwitch_mdsoya": "Conditional Image/Segs Switch (Soya)",
    "DetailerDistributorStarter_mdsoya": "Detailer Distributor Starter (Soya)",
    "DetailerDistributorPipe_mdsoya": "Detailer Distributor Pipe (Soya)",
    "SoyaBatchDetailer_mdsoya": "Soya Batch Detailer (Soya)",
    "MaskAndSegsBBox_mdsoya": "Mask AND Segs BBox (Soya)",
    "SegsLabelTransfer_mdsoya": "SEGS Label Transfer (Soya)",
    "SoyaColorAdjustConfig_mdsoya": "Color Adjust Config (Soya)",
    "SoyaPoseJsonConverter_mdsoya": "Pose JSON Converter (Soya)",
    "SoyaStringToFloat_mdsoya": "String to Float (Soya)",
    "SoyaFaceDetailerToggle_mdsoya": "Face Detailer Toggle (Soya)",
    "SoyaFaceDetailerToggleV2_mdsoya": "Face Detailer Toggle V2 (Soya)",
    "SoyaHandDetailerToggle_mdsoya": "Hand Detailer Toggle (Soya)",
    "SoyaSimpleEyeCollector_mdsoya": "Soya Simple Eye Collector (Soya)",
    "SoyaSegModelProvider_mdsoya": "Soya Seg Model Provider (Soya)",
    "SoyaFaceIDModelSwitch_mdsoya": "Soya FaceID Model Switch (Soya)",
    "SoyaPassthrough_mdsoya": "Passthrough (Soya)",
    "SoyaModelPatcherRefresh_mdsoya": "ModelPatcher Refresh (Soya)",
    "SoyaStableModelPatcherReuse_mdsoya": "Stable ModelPatcher Reuse (Soya)",
    "SoyaDiagnosticStableModelReuse_mdsoya": "Diagnostic Stable Model Reuse (Soya)",
    "SoyaDiagnosticModelProbe_mdsoya": "Diagnostic Model Probe (Soya)",
    "SoyaDiagnosticConditioningProbe_mdsoya": "Diagnostic Conditioning Probe (Soya)",
    "SoyaDiagnosticLatentProbe_mdsoya": "Diagnostic Latent Probe (Soya)",
    "SoyaDiagnosticImageProbe_mdsoya": "Diagnostic Image Probe (Soya)",
    "SoyaIPAdapterPatchCleaner_mdsoya": "IPAdapter Patch Cleaner (Soya)",
    "SoyaHiresfixToggle_mdsoya": "Hiresfix Toggle (Soya)",
    "SoyaUpscaleToggle_mdsoya": "Upscale Toggle (Soya)",
    "SoyaControlNetToggle_mdsoya": "ControlNet Toggle (Soya)",
    "SoyaResizeToggle_mdsoya": "Resize Toggle (Soya)",
    "SoyaRefImageLoader_mdsoya": "레퍼런스이미지로드 (Soya)",
    "SoyaTextSender_mdsoya": "Text Sender (Soya)",
    "SoyaFloatToInt_mdsoya": "Float to Int (Soya)",
    "SoyaMultiply_mdsoya": "Multiply (Soya)",
    "SoyaStripExtension_mdsoya": "Strip Extension (Soya)",
    "SoyaShortSide_mdsoya": "Short Side (Soya)",
    "SoyaToString_mdsoya": "To String (Soya)",
    "SoyaWD14Tagger_mdsoya": "WD14 Tagger (Soya)",
    "SoyaAnimaTagger_mdsoya": "Anima Tagger (Soya)",
    "SoyaIPAdapterEmbedCache_mdsoya": "IPAdapter Embed Cache (Soya)",
    "SoyaIPAdapterEmbedsToggle_mdsoya": "IPAdapter Embeds Toggle (Soya)",
    "SoyaFaceEmbedCache_mdsoya": "Face Embed Cache (Soya)",
    "SoyaWeightedCombineEmbeds_mdsoya": "Weighted Combine Embeds (Soya)",
    "SoyaIPAdapterWeightCalc_mdsoya": "IPAdapter Weight Calc (Soya)",
    "SoyaBatchLoraLoader_mdsoya": "Batch LoRA Loader (Soya)",
    "SoyaScaleBy_mdsoya": "Scale By (Soya)",
    "FilterImagesByName_mdsoya": "Filter Images By Name (Soya)",
    "SoyaOptionalImageByName_mdsoya": "Optional Image By Name (Soya)",
    "SoyaDetectAndCrop_mdsoya": "Detect And Crop (Soya)",
    "SoyaClipEmbedSaver_mdsoya": "CLIP Embed Saver (Soya)",
    "SoyaFaceEmbedCacheV2_mdsoya": "Face Embed Cache V2 (Soya)",
    "SoyaPathResolver_mdsoya": "Path Resolver (Soya)",
    "SoyaIPAPatchConfig_mdsoya": "Face Match Config (Soya)",
    "SoyaIPAPatchMaker_mdsoya": "Face Match (Soya)",
    "SoyaHiresfixSpectrumToggle_mdsoya": "Hiresfix Spectrum Toggle (Soya)",
    "SoyaIPAApplyFacePatches_mdsoya": "IPA Apply Face Patches (Soya)",
    "SoyaHiresfixDDToggle_mdsoya": "Hiresfix DD Toggle (Soya)",
    "SoyaEyeStateDetector_mdsoya": "Eye State Detector (Soya)",
    "SoyaEyeTagOverride_mdsoya": "Eye Tag Override (Soya)",
    "SoyaCharLoraFaceDetailer_mdsoya": "Char LoRA Face Detailer (Soya)",
    "SoyaApplyMask_mdsoya": "Apply Mask (Soya)",
    "SoyaCharLoraEyeDetailer_mdsoya": "Char LoRA Eye Detailer (Soya)",
    "SoyaPromptParser_mdsoya": "Prompt Parser (Soya)",
    "SoyaAssetV2PromptParser_mdsoya": "Asset V2 Prompt Parser (Soya)",
    "SoyaQwenEditPromptParser_mdsoya": "Qwen Edit Prompt Parser (Soya)",
    "SoyaQwenEditConditioning_mdsoya": "Qwen Edit Conditioning v2 (Soya)",
    "SoyaMiniMaxH3ReferenceToImage_mdsoya": "MiniMax H3 REF2I T=1 (Soya Experimental)",
    "SoyaAnimaLLLiteApply_mdsoya": "Anima LLLite Inpainting Apply (Soya)",
    "SoyaFirstSampler_mdsoya": "1st sampler",
    "SoyaSpectrumModGuidanceOptions_mdsoya": "Spectrum Mod Guidance Options",
    # main-only (V3 + ray)
    "SoyaProcessDivider_mdsoya": "Soya Process Divider (Soya)",
    "SoyaProcessCollector_mdsoya": "Soya Process Collector (Soya)",
    "SoyaColorAdjust_mdsoya": "Color Adjust (Soya)",
    "SoyaMaskRangeAdjust_mdsoya": "Mask Range Adjust (Soya)",
    "SoyaMaskBrightness_mdsoya": "Mask Brightness (Soya)",
    "TimeStart_mdsoya": "Time Start (Soya)",
    "TimeEnd_mdsoya": "Time End (Soya)",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']

WEB_DIRECTORY = "./soya_scheduler/web"

# Soya Model Manager – web extension
from .soya_model_manager import WEB_DIRECTORY as _mm_web  # noqa: F401

# Set up API routes
register_memory_cleanup()
register_anima_tagger_memory_cleanup()

try:
    from .soya_scheduler.server import setup_routes
    setup_routes()
except Exception as e:
    print(f"[Soya:Scheduler] Failed to setup routes: {e}")

# Soya Model Manager – API routes
try:
    from .soya_model_manager import setup_routes as _mm_setup
    _mm_setup()
except Exception as e:
    print(f"[Soya:ModelManager] Failed to setup routes: {e}")

# BEGIN SOYA ILLUSTRATION V2
from .soya_illustration_json_v2 import register_illustration_v2
register_illustration_v2(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
# END SOYA ILLUSTRATION V2

# BEGIN SOYA WORKSHOP VRAM
try:
    from .soya_workshop_vram import install_workshop_vram_manager
    install_workshop_vram_manager()
except Exception as e:
    print(f"[Soya:WorkshopVRAM] Failed to install bidirectional VRAM manager: {e}")
# END SOYA WORKSHOP VRAM

# BEGIN SOYA GEMMA VISION
from .soya_gemma4_vision import register_gemma4_vision
register_gemma4_vision(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
# END SOYA GEMMA VISION

# BEGIN SOYA STRATA VISION
from .soya_strata_vision import register_strata_vision
register_strata_vision(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
# END SOYA STRATA VISION

# BEGIN SOYA SEE-THROUGH EXPERIMENTAL
from .soya_see_through import register_see_through
register_see_through(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
# END SOYA SEE-THROUGH EXPERIMENTAL

from .soya_moss_spatial_lora import SoyaMossSpatialLoraV2_mdsoya
NODE_CLASS_MAPPINGS["SoyaMossSpatialLoraV2_mdsoya"] = SoyaMossSpatialLoraV2_mdsoya
NODE_DISPLAY_NAME_MAPPINGS["SoyaMossSpatialLoraV2_mdsoya"] = "MOSS BBox LoRA (Soya)"
