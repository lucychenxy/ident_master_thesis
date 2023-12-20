import time
from parameterized_modules import get_parameterized_db
from timor.configuration_search.LiuIterator import Science2019 as RobGenerator

db = get_parameterized_db()
rob_iterator = RobGenerator(db=db, min_dof=3, max_dof=6, max_links_before_first_joint=1, max_links_after_last_joint=1)
rob_list = []
num_rob = 8000
print(len(rob_iterator))

start_time = time.time()
while True:
    try:
        item = next(rob_iterator)
        print(item.original_module_ids)
        rob_list.append(item)
        if len(rob_list)==num_rob:
            end_time = time.time()
            print(f'Time for generating {num_rob} is {end_time-start_time}s')
            break
    except StopIteration:
        end_time = time.time()
        print(f'Time for generating {len(rob_list)} is {end_time-start_time}s')
        print(f'The num of maximum generated robs is {len(rob_list)}')
        break