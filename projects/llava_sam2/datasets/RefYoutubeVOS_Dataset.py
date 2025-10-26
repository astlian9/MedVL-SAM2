from .ReVOS_Dataset import VideoReVOSDataset
import json
import pickle

class VideoRefYoutubeVOSDataset(VideoReVOSDataset):

    def json_file_preprocess(self, expression_file, mask_file):
        # prepare expression annotation files
        with open(expression_file, 'r') as f:
            expression_datas = json.load(f)['videos']

        metas = []
        anno_count = 0  # serve as anno_id
        vid2metaid = {}
        for vid_name in expression_datas:
            vid_express_data = expression_datas[vid_name] # vid_name: id of each video in the dataset
            # vid_express_data: {'expression':expression text dict, 'frames': list of image frame ids of this video}
            # vid_express_data['expressions']: {'id':{'exp':expression text sentence, 'obj_id':obj_id},...}
            vid_frames = sorted(vid_express_data['frames']) # frame list of each video
            vid_len = len(vid_frames)

            exp_id_list = sorted(list(vid_express_data['expressions'].keys())) #list of expression ids for each video
            for exp_id in exp_id_list:
                exp_dict = vid_express_data['expressions'][exp_id]
                meta = {}
                meta['video'] = vid_name
                meta['exp'] = exp_dict['exp']  # str
                meta['mask_anno_id'] = [str(anno_count), ]
                if 'obj_id' in exp_dict.keys():
                    meta['obj_id'] = exp_dict['obj_id']
                else:
                    meta['obj_id'] = [0, ]  # Ref-Youtube-VOS only has one object per expression
                meta['anno_id'] = [str(anno_count), ]
                anno_count += 1
                meta['frames'] = vid_frames
                meta['exp_id'] = exp_id
                meta['length'] = vid_len
                # meta" {'video': video_id, 'exp': expression_sentence, 'mask_anno_id': [0,],
                #        'obj_id': object_id, 'anno_id': [0,], 'frames':frame_list of each video,
                #        'exp_id': exp_id of this expression, 'length': length of frame_list}
                metas.append(meta) # len(metas) = No. of videos * No. expressions of each video
                if vid_name not in vid2metaid.keys():
                    vid2metaid[vid_name] = []
                vid2metaid[vid_name].append(len(metas) - 1)
                # vid2metaid: dict of list: {'vid_name':[meta_id0, meta_id1,.....],...}
                # vid2metaid[vid_name]: stores the ids of meta that belongs to this video

        # process mask annotation files
        with open(mask_file, 'rb') as f:
            mask_dict = pickle.load(f)
        return vid2metaid, metas, mask_dict
