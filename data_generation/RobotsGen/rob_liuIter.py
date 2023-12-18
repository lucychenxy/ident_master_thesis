from modules import get_parameterized_db
from timor.configuration_search.LiuIterator import Science2019 as RobGenerator

db = get_parameterized_db()
rob_iterator = RobGenerator(db=db, min_dof=3, max_dof=6, max_links_before_first_joint=1)
assembly = next(rob_iterator)
print(assembly)