import polars as pl
from collections import Counter
from itertools import combinations
import numpy as np
import ast
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import copy
import networkx as nx
import random
from uuid import uuid4
import math
from time import sleep, time

from utils.aux_funcs import calc_time_diff

class BuildsMaker:
    def __init__(self, territories, G, convoy_pairs, convoyable_countries):
        self.territories = territories
        self.G = G
        self.convoy_pairs = convoy_pairs
        self.convoyable_countries = convoyable_countries

    def make_builds(self, units_df, territories_df, loss_fn, policy = None, human = False, model = None, unit_rewards = None, active_country=None, naive_builds_policy=None, rewards_calculator=None, country_iter_list = None):
        begin = time()
        builds_output_dict = {}
        for c in country_iter_list:
            # if naive_builds_policy is not None and c!=active_country:
            #     policy = naive_builds_policy
            # else:
            #     policy = policy
            num_builds = (
                territories_df.filter(
                    (pl.col('sc_control') == c) &
                    (pl.col('sc') == True) &
                    (pl.col('coast') == False)
                ).collect().height -
                units_df.filter(pl.col('owner') == c).collect().height
            )
            # print(f"{c=}, {num_builds=}")
            if num_builds > 0:
                if human:
                    b = input('Enter builds [(location, unit type)]: ')
                    b = ast.literal_eval(b)
                    valid_locs = territories_df.filter(
                        (pl.col('start_control') == c) &
                        (pl.col('sc'))
                    ).collect()['country'].to_list()
                    occupied_locs = units_df.collect()['location'].to_list()
                    controlled_locs = territories_df.filter(pl.col('controlled_by') == c).collect()['country'].to_list()
                    for l, ut in b:
                        assert l in valid_locs, 'cannot build in {}, not a starting supply center for {}'.format(l, c)
                        assert l not in occupied_locs, 'cannot build in {}, territory is already occupied'.format(l)
                        assert l in controlled_locs, "cannot build in {}, no longer under {}'s control".format(l, c)
                        build_country_ut = territories_df.filter(pl.col('country') == l).collect()['unit_type'][0]
                        assert ut == build_country_ut or build_country_ut == 'both', 'cannot build a {} in {}, choose the other unit type'.format(ut, c)
                    b = [(a[0], a[1], c, str(uuid4())) for a in b]
                    new_builds = pl.DataFrame(b, schema=units_df.collect().columns).lazy()
                    units_df = pl.concat([units_df, new_builds])
                else:
                    for build in range(num_builds, 0, -1):
                        build_policy_out = policy(num_builds, c, model, units_df, loss_fn, territories_df)
                        try:
                            build_loc, army_proba, grads = build_policy_out
                        except ValueError:
                            build_loc, army_proba, grads = build_policy_out, np.nan, np.nan
                        # print(f"{build=}, {build_loc=}")
                        if build_loc[0] is not None:
                            metadata = {"is_active": None, "out_probs_ind": None, "grads_ind": None, "model_ver": None}
                            if c == active_country:
                                metadata["is_active"] = True
                            else:
                                metadata["is_active"] = False
                            build_loc = (build_loc[0], build_loc[1], c, str(uuid4()), metadata)
                            builds_output_dict[build_loc[3]] = {'rewards': [], 'grads': grads, 'owner': c}
                            new_build = pl.DataFrame([build_loc], schema=units_df.collect().columns).lazy()
                            units_df = pl.concat([units_df, new_build])
            if num_builds < 0:
                if human:
                    b = input('Enter units to disband (list of countries): ')
                    units_df = units_df.filter(~pl.col('location').is_in(b))
                else:
                    for disband in range(num_builds, 0, 1):
                        build_rewards_list = []
                        disband_policy_out = policy(num_builds, c, model, units_df, loss_fn, territories_df)
                        try:
                            disband_loc, army_proba, grads = disband_policy_out
                        except ValueError:
                            print(disband_policy_out)
                            disband_loc, army_proba, grads = (disband_policy_out, np.nan), np.nan, np.nan
                        try:
                            unit_id = units_df.filter(pl.col('location') == disband_loc[0]).collect()['unit_id'][0]
                        except IndexError as e:
                            print(units_df.collect())
                            print(disband_loc)
                            raise e
                        if c == active_country:
                            build_rewards_list.append(rewards_calculator.calc_unit_performance_reward(units_df, c, unit_id, unit_rewards))
                        builds_output_dict[unit_id] = {'rewards': build_rewards_list, 'grads': grads, 'owner': c}
                        units_df = units_df.filter(~(pl.col('location') == disband_loc[0]))
        calc_time_diff(begin, 'make_builds')
        # Reset index equivalent - Polars doesn't have index, but we can ensure proper ordering
        return units_df, builds_output_dict