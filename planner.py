# import
import heapq
import json
import copy
import time
import os
import sys
# import - alias
import numpy as np

# from import 
from collections import defaultdict
from collections import deque

# from import - customized module
from class_definition import *
from constant_definition import *

sys.setrecursionlimit(10**7)
np.set_printoptions(linewidth=np.inf)
np.set_printoptions(suppress=True, precision=2)

program_directory = os.path.dirname(os.path.abspath(__file__))
class Planner:
    """
    한 입력 파일에 대해 화물 배치 계획을 생성하는 클래스

    Attributes:
        input_file_full_link (str): 입력 파일의 전체 경로
        cargoes_file_full_link (str): 이전 항에서의 선적 상태가 필요한 경우 사용하는 화물 파일 경로
        output_directory (str): 결과 출력 경로

        algorithm_on_port (int): 알고리즘이 동작 중인 포트 번호
        planning_deadline (int): 백트래킹 최대 실행 시간 (초 단위)
        priority_type_boundary (list[int]): priority 계산 기준, 일반적으로 데크 높이 종류의 범위를 고려하여 설정됨

        total_storage (int): 선박의 전체 적재 용량
        main_gate (str): 선박의 입구 위치
        use_node_pass_by_rate (bool): Node Pass By Rate를 사용할지 여부를 나타내는 플래그
        node_pass_by_rate (int): Node Pass By Rate를 사용할 경우 백분율
        ports (list): 각 포트에 대한 정보를 저장
        bookings (dict): 예약 화물 정보
        vessels (list): 선박 정보
        already_existing_cargoes (list): 이전 항에서 선적되어 미리 존재하는 화물 목록

        link_adj (list): RORO 선박의 노드 연결 정보를 배열 형태로 저장
        link_dist (list): 연결된 노드 간의 거리 정보를 저장
        is_path_node (set): 경로에 해당하는 노드를 기록하는 집합, 선적하지 않는 노드를 설정
        valid_nodes (list): height가 0이 아닌 노드
    
        block_start (list): 각 블록의 입구 노드 정보를 저장
        block (list): 각 데크의 블록 정보를 저장
        block_adj (list): 블록 자동 생성을 위한 새로운 노드들의 연결 정보를 저장
        blocks_capacity (list): 각 블록의 용량 정보

        priority (list): 선적 계획 대상 화물의 우선순위를 저장
        visited_polpod (list): 특정 (pol, pod, height_type) 조합의 화물이 모두 선적되었음 을기록
        cargo_aeu (list): POL, POD, height_type 형식으로 화물 양을 저
        cargo_unit (list): POL, POD, height_type 형식으로 화물 수를 저장
        cargo_ids (list): 동일한 POL, POD를 가진 화물 리스트
        child_cargo (list): 자식 화물의 (pol, pod) 조합
        child_aeu (list): 자식 화물의 총량
        parent_count (list): 부모 화물 수를 (pol, pod) 단위로 카운트

        start_time (int): 백트래킹 시작 시간을 저장해 알고리즘 실행 시간 제한
        left_cargo_aeu (list): 특정 항에서 선적 예정인 화물 양
        left_container_aeu (list): 특정 항의 남은 적재 가능 공간
        min_remaining_unit (int): 백트래킹 중 가장 좋은 해의 남은 화물 수

        local_cargo_state (Any): 로컬 화물 상태
        local_node_state (Any): 로컬 노드 상태
        local_cargo_aeu (Any): 로컬 화물의 AEU 상태
        local_visited_polpod (Any): 로컬 (pol, pod) 화물 방문 여부
        local_bookings (Any): 로컬 예약 화물 상태
        local_parent_count (Any): 로컬 부모 화물 개수
        local_priority (Any): 로컬 priority 정보
        local_cargo_unit (Any): 로컬 화물 수
        local_left_cargo_aeu (list): 백트래킹 시 남아있는 화물의 AEU
        local_left_container_aeu (list): 백트래킹 시 남아있는 선적 공간
        fail_cargo_data (list): 선적 실패한 화물 저장 목록

        node_state (list): 각 항의 노드 상태를 저장
        blocks_for_height_type (list): height_type별 선적 가능한 블록 정보
        
        total_rehandling_cargo_dict (defaultdict): 재취급 화물 정보를 저장하는 딕셔너리
        total_rehandling_cargo_list (list): 재취급 화물 목록
        origin_bookings (list): 이전 항의 예약 화물 정보
        node_state_for_simulation (list): 선적 및 하역 시뮬레이션에 필요한 화물 상태
        cargo_state (defaultdict): 특정 화물이 저장된 노드들을 기록

        load_order (list): 각 항의 선적 순서
        unload_order (list): 각 항의 하역 순서

        node_info (list): 입력 데이터를 그대로 저장하는 용도로 사용하고, 'path' 필드와 'distance' 필드를 추가로 정의
        deck_count (int): 데크 수
        hold_count (int): 홀드 수, 기본적으로 4로 설정
        port_id_to_seq (dict): 포트 ID와 시퀀스를 매핑

        height_type_boundary (list): 데크 높이 종류에 따른 화물의 height_type을 정의
    """
    def __init__(self, input_file_full_link, cargoes_file_full_link):

        ###############################
        ##### 입출력 파일 경로 관련 부분 ####

        self.input_file_full_link = input_file_full_link

        # 2번째 포트 이후에서 동작한다면 이전 항에서의 선적 상태가 필요함
        self.cargoes_file_full_link = cargoes_file_full_link

        # 결과 출력 경로, 입력 파일에 정의되어 있음
        self.output_directory = ''

        ##### 입출력 파일 경로 관련 부분 ####
        ###############################



        ###############################
        ## 사용자가 설정할 수 있는 설정 요소 ##
        self.algorithm_on_port = int(self.input_file_full_link.split('.json')[0].split('PORT')[-1]) # 몇번째 포트에서 알고리즘이 동작중인가
        
        # 입력 파일에 포트 번호에 대한 정보를 추가하여 그것을 파싱하여 사용하는 것이 옳을 듯함

        self.planning_deadline = 12 # 백트래킹 시간(초)

        self.priority_type_boundary = [i for i in range(100)] # priority 계산할 때 기준, 데크 높이 종류가 100종류를 넘길 일은 없겠지
        
        # self.priority_type_boundary = [2, 6, 100] # height type 0,1,2를 priority 계산시 같이 고려, height type 3,4,5,6을 priority 계산시 같이 고려
        # 시도해본 결과 별로 효과가 없었음
        ## 사용자가 설정할 수 있는 설정 요소 ##
        ###############################
        
        
        ###############################
        ### 알고리즘 동작시 사용되는 변수들 ###

        ########################################
        # 그 중 입력 파일에 (거의)직접적으로 존재하는 요소들 #
        self.total_storage = 0 # 배의 전체 용량
        self.main_gate = '' # 선박 입구
        self.use_node_pass_by_rate = True # Node Pass By Rate를 사용할 것인가?
        self.node_pass_by_rate = 0 # 사용한다면 몇 %로?
        self.ports = [None] # 포트 정보
        self.bookings = dict() # 예약 화물 정보
        self.vessels = [None] # 선박 정보
        self.already_existing_cargoes = [] # 이미 존재하는 화물
        # 그 중 입력 파일에 (거의)직접적으로 존재하는 요소들 #
        ########################################


        ########################################
        ######## 블록 생성에 사용되는 변수들 ##########
        self.link_adj = [] # RORO 선박 노드들의 링크를 배열 형태로 저장함. 
        # 예를 들어 (3번 데크, 2번 홀드, 1번(A) 노드) 와 (3번 데크, 1번 홀드, 7번(G) 노드), (3번 데크, 2번 홀드, 2번(B) 노드) 가 연결되어 있다면
        # self.links[3][2][1] = [(3, 1, 7), (3, 2, 2)] 와 같이 저장됨.

        self.link_dist = [] # link_adj로 연결된 노드들 간의 거리를 따로 저장함
        # self.links[3][2][1] = [11, 10] 과 같이 저장됨.
        # (3, 1, 7)까지의 거리는 11, (3, 2, 2)까지의 거리는 10이라는 의미
        # 이로서 모든 노드들간의 관계를 저장할 수 있음.

        self.is_path_node = set() # 데크끼리의 경로에 해당하는 모든 노드를 기록.
        # 기본적으로 여기서 True를 가지는 노드들에는 선적하지 않기.

        # 블록 생성 후 valid_nodes에 있지만 블록에는 없는 노드들을 새로운 블록으로 등록
        # 램프노드이지만 경로로 이용되지 않는 노드가 새로운 블록으로 등록됨
        self.valid_nodes = []

        self.block_start = [] # 각 블록에는 블록의 입구 노드가 필요함. 데크별 입구 노드들을 저장하는 리스트. ex) self.block_start[3] = [(3, 2, 1), ...] 
        self.block = [] # block의 정보를 저장. self.block[5] = [5번 데크의 블록1, 5번 데크의 블록2 . . .]
        self.block_adj = [] # block 자동 생성을 위한 새로운 노드들의 링크를 저장 - 사이클이 없는 트리 구조
        self.blocks_capacity = [] # 각 블록의 용량이 저장됨. ex) self.blocks_capacity[2][0] = 242.2 는 2번 데크의 첫번째 블록의 용량이 242.2 AEU 라는 뜻
        ######## 블록 생성에 사용되는 변수들 ##########
        ########################################


        ########################################
        ### 선적 계획할 화물을 선택할 때 사용할 변수 ####
        self.priority = [] # 선적 계획 대상 화물을 선택하기 위한 priority를 저장
        self.visited_polpod = [] # 화물을 선택할 때 (pol, pod, height_type)쌍의 화물을 모두 선적했다면 
        # visited_polpod[pol][pod][height_type] = True 로 바꿔줘야 함

        self.cargo_aeu = [] # POL, POD, height_type 형식으로 화물의 양만 저장한 Array
        # self.cargo_aeu[2][5][3] = 30 (AEU) -> 2번에서 선적되어 5번에서 하역되는 화물들 중 height_type이 3인 화물은 30 AEU

        self.cargo_unit = [] # POL, POD, height_type 형식으로 화물의 수만 저장한 Array
        # self.cargo_unit[2][5][3] = 20 (Unit)

        self.cargo_ids = [] # 같은 POL, POD를 가지는 화물들을 리스트 형식으로 저장함. 
        # self.cargo_ids[2][5] = [111(Booking Id), 222, 333, ...] 

        self.child_cargo = [] # 내 자식 화물 (pol, pod)쌍
        # self.child_cargo[2][5] = [(2, 3), (3, 5), ...] # 화물이 없는 (pol, pod) 쌍은 요소가 아님

        self.child_aeu = [] # 내 자식 화물의 총량
        # self.child_aeu[2][5] = self.cargo_aeu[2][3][:] + self.cargo_aeu[3][5][:] + ...

        self.parent_count = [] # 내 부모 화물 수 - (pol, pod) 단위로 카운팅
        ### 선적 계획할 화물을 선택할 때 사용할 변수 ####
        ########################################
        
        ########################################
        ############ 백트래킹 관련 변수 #############
        self.start_time = 0 # 백트래킹을 시작할 때의 시간을 저장해야 특정 시간 이상 알고리즘이 동작하지 않도록 할 수 있음.


        # 백트래킹중 실패 여부를 탐지할 때 필요한 변수 #
        self.left_cargo_aeu = [] # 특정 항에서 더 선적 계획될 화물을 저장한다.
        # self.left_cargo_aeu[4][1] 이라고 하면 4번 항구를 떠날 시점에 선적되어 있어야 하는 모든 height_type이 1인 화물들 중 선적 계획되지 않은 화물의 양을 의미한다.
        self.left_container_aeu = [] # 특정 항에서 수용할 수 있는 여유 공간을 의미한다.
        # self.left_container_aeu[4][1] 이라고 하면 4(PortSeq)번 항구를 떠날 시점에 선적되어 있어야 하는 모든 height_type이 1인 화물들이 선적될 수 있는 남은 수용량을 의미한다.
        
        # 백트래킹중 가장 좋았던 해를 저장해야 함 #
        self.min_remaining_unit = 100000000
        self.local_cargo_state = None
        self.local_node_state = None
        self.local_cargo_aeu = None
        self.local_visited_polpod = None
        self.local_bookings = None
        self.local_parent_count = None
        self.local_priority = None
        self.local_cargo_unit = None
        self.local_left_cargo_aeu = []
        self.local_left_container_aeu = []
        self.fail_cargo_data = [] # 선적 실패한 화물은 여기에 저장해두자...ㅠㅠ
        ############ 백트래킹 관련 변수 #############
        ######################################## 

        self.node_state = [] # RORO 선박의 데크, 홀드, 노드 구조를 배열 형태로 저장함.
        # 각 element는 총 적재량과 현재 적재량, 높이 정보를 가지고 있음.
        # 예를 들어 "4번 항구에서 6번 데크, 3번 홀드, B노드의 상태"에 대한 정보는 self.node_state[6][3][2][4] = [10.3(남은 적재량) , 5.2(height), 'TD', [(Booking1, unit1), (Booking2, unit2) . . .]]와 같이 저장됨.

        self.blocks_for_height_type = [] 
        # self.blocks_for_height_type[1][5][3] = pol이 1이고 pod가 5, height_type이 3인 화물에 대한 선적 가능한 block들의 list
        # 각 항마다 배의 높이가 변해야 할 수도 있기에 [pol][pod]가 존재 (지금은 모든 항에서 배의 구조가 같으므로 상관이 없음)
        
        ### 알고리즘 동작시 사용되는 변수들 ###
        ###############################


        ###############################
        # 각 포트별 선하적 시뮬레이션을 위한 변수 #
        self.total_rehandling_cargo_dict = defaultdict(list) # 각 항에서 재취급이 일어난 모든 화물을 저장
        self.total_rehandling_cargo_list = [] # 각 항에서 재취급이 일어난 모든 화물을 저장
        # dict는 (deck, hold, node_number) 형태의 node를 key로 하고, (booking_id, unit_count) 를 value로 함
        # list는 단순히 booking 클래스 형태로 구성된 dict를 저장함. (참고 - 1474 line)
        
        self.origin_bookings = [] # 이전 항에서 있던 예약 화물 정보
        self.node_state_for_simulation = [] # self.node_state_for_simulation 변수는 선적과 하역을 시뮬레이션하면서 실제 배에 선적되어 있는 화물만을 저장하는 용도
        self.cargo_state = defaultdict(list) # 특정 화물이 어느 노드들에 저장되어있는지 저장. 
        #이 변수를 보고 node_state_for_simulation에 선적할 수 있음

        self.load_order = [] # 각 항에서 선적 순서를 저장할 변수
        self.unload_order = [] # 각 항에서 하역 순서를 저장할 변수
        # 각 포트별 선하적 시뮬레이션을 위한 변수 #
        ###############################

        
        ###############################
        ### 그 외 전체적으로 필요한 변수들 ###
        self.node_info = [] # node info는 인풋 데이터를 그대로 저장해놓기 위한 변수.
        # self.node_info[5][4][1] 는 (5번 데크, 4번 홀드, 1번 노드(B))를 의미함
        # self.node_info[5][4][1]['path'] 와 self.node_info[5][4][1]['distance'] 가 이후에 추가로 정의됨
        
        self.deck_count = 0 # Input에 따라 달라짐
        self.hold_count = 4 # 하드코딩.. 문제가 생길 지도
        self.port_id_to_seq = dict()

        self.height_type_boundary = [] # 데크의 높이 종류에 따라서 화물의 height_type을 정해야 함
        # 데크의 높이 종류가 1, 2, 3이라면 최소 간격을 고려하여 <=0.95, 0.95< and <=1.95, 1.95< and <=2.9 처럼 총 3가지로 나눌 수 있음

        self.existing_cargo_ids = []
        self.backtrack_times = 0
        ### 그 외 전체적으로 필요한 변수들 ###
        ###############################
    
    def get_input(self):
        """
        입력 파일의 정보를 읽어 알고리즘 실행을 위한 변수들에 값을 할당한다.
        """
        print()
        print(self.algorithm_on_port)
        global program_directory
        data_dict = json.load(open(self.input_file_full_link, 'r'))
        self.node_pass_by_rate = data_dict['InputParam']['NodePassByRate']
        self.output_directory = program_directory + '/' + data_dict['InputParam']['ResultFolder']
        os.makedirs(self.output_directory, exist_ok=True)
        main_gate = data_dict['InputParam']['MainGateNodeID']
        self.main_gate = (int(main_gate[:-2]), int(main_gate[-2]), ord(main_gate[-1])-65)
        print("Node Pass By Rate :", self.node_pass_by_rate)
        print("Main Gate :", self.main_gate)

        for port in data_dict['PortRotations']:
            self.ports.append(Port(port['PortId'], int(port['PortSeq']), port['PortName']))
            self.port_id_to_seq[port['PortId']] = int(port['PortSeq'])
        self.fail_cargo_data = [[] for _ in range(len(self.ports)+1)]

        for deck in data_dict['VesselDefine']:
            self.vessels.append(Deck(deck['DeckNo'], deck['PermittedCargoType'], deck['DeckCOG'], deck['Nodes'], deck['Links'], deck['HeightSteps'], deck['LiftableLinks'], deck['RampLinks']))
        
        self.deck_count = len(self.vessels)-1

        self.node_info = [[ defaultdict(dict) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]
        self.node_state = [[ defaultdict(list) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]
        self.node_state_for_simulation = [[ defaultdict(list) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]
        self.link_adj = [[ defaultdict(list) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]
        self.link_dist = [[ defaultdict(list) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]
        self.block_adj = [[ defaultdict(list) for _ in range(self.hold_count+1)] for _ in range(self.deck_count+1)]

        ramp_storage = 0
        valid_storage = 0
        for vessel in self.vessels[1:]:
            for link in vessel.links:
                node1 = link['Node1Id'] 
                node2 = link['Node2Id']

                node1_deck, node1_hold, node1_node = int(node1[:-2]), int(node1[-2]), ord(node1[-1])-65
                node2_deck, node2_hold, node2_node = int(node2[:-2]), int(node2[-2]), ord(node2[-1])-65

                link_distance = float(link['Distance']) if 'Distance' in link.keys() else 0
                
                self.link_adj[node1_deck][node1_hold][node1_node].append((node2_deck, node2_hold, node2_node))
                self.link_adj[node2_deck][node2_hold][node2_node].append((node1_deck, node1_hold, node1_node))

                self.link_dist[node1_deck][node1_hold][node1_node].append(link_distance)
                self.link_dist[node2_deck][node2_hold][node2_node].append(link_distance)

            for node in vessel.nodes:
                nodeid = node['NodeId']
                deck, hold, node_number = int(nodeid[:-2]), int(nodeid[-2]), ord(nodeid[-1])-65
                self.node_state[deck][hold][node_number] = [[node['NodeAEU'], node['HeightValue'], node['NodeType'], []] for _ in range(len(self.ports)+1)]
                self.node_info[deck][hold][node_number] = node
                
                self.total_storage += float(node['NodeAEU'])

                if node['NodeType'] == 'RP':
                    ramp_storage += float(node['NodeAEU'])
                
                if node['HeightValue'] >= 0.1:
                    valid_storage += float(node['NodeAEU'])
                    self.valid_nodes.append((deck, hold, node_number))

        print("Total Storage :", self.total_storage)
        print("Ramp Storage :", ramp_storage)
        print("Valid Storage :", valid_storage)
        self.block = [[] for _ in range(self.deck_count+2)]

        self.set_path_node()
        self.set_distance_to_all_nodes()
        self.generate_block()
        self.set_block_type()

        self.cargo_unit = np.zeros(shape=(len(self.ports)+1, len(self.ports)+1, len(self.height_type_boundary)))
        self.cargo_aeu = np.zeros((len(self.ports), len(self.ports)+1, len(self.height_type_boundary)))
        self.cargo_ids = [[[[] for _ in range(len(self.height_type_boundary))] for _ in range(len(self.ports)+1)] for _ in range(len(self.ports))]
        self.priority = np.zeros((len(self.ports), len(self.ports)+1, len(self.priority_type_boundary)))
        self.child_cargo = [[[[] for _ in range(len(self.height_type_boundary))] for _ in range(len(self.ports)+1)] for _ in range(len(self.ports))]
        self.parent_count = np.zeros((len(self.ports), len(self.ports)+1))

        self.left_cargo_aeu = np.zeros(shape=(len(self.ports), len(self.height_type_boundary)))
        self.left_container_aeu = np.zeros(shape=(len(self.ports), len(self.height_type_boundary)))
        self.visited_polpod = [[[False for _ in range(len(self.height_type_boundary))] for _ in range(len(self.ports)+1)] for _ in range(len(self.ports)+1)]
        total_unit = 0
        for i, booking in enumerate(data_dict['Bookings']):
            total_unit += int(booking["Unit"])

            height_type = 0
            for i, boundary in enumerate(self.height_type_boundary):
                if float(booking["Height"]) > boundary:
                    height_type = i+1

            self.bookings[booking["BookingId"]] = Booking(booking["BookingId"], float(booking["UnitAEU"]), int(booking["Unit"]), self.port_id_to_seq[booking["POL"]], self.port_id_to_seq[booking["POD"]], float(booking["Height"]), float(booking["UnitWeight"]), booking["CargoType"], float(booking["Length"]) if "Length" in booking.keys() else 0, float(booking["Width"]) if "Width" in booking.keys() else 0, booking["Shape"] if "Shape" in booking.keys() else 0, height_type)
            booking2 = self.bookings[booking["BookingId"]]
            
            for height_type in range(len(self.height_type_boundary)):
                if float(booking["Height"]) <= self.height_type_boundary[height_type]:
                    self.left_cargo_aeu[booking2.pol:booking2.pod, height_type] += float(booking["UnitAEU"]) * int(booking["Unit"])
                    break

        print("Total Unit :", total_unit)
        
        # 존재하는 화물 체크
        if self.algorithm_on_port != 1:
            cargoes_dict = json.load(open(self.cargoes_file_full_link, 'r'))
            for data in cargoes_dict['LoadCargoData']:
                deck = data['Deck']
                for node in data['Nodes']:
                    nodeid = node['NodeId']
                    deck, hold, node_number = int(nodeid[:-2]), int(nodeid[-2]), ord(nodeid[-1])-65
                    for cargo in node['Cargo']:
                        self.node_state_for_simulation[deck][hold][node_number].append((cargo['BookingId'],  cargo['Unit']))
                        self.cargo_state[cargo['BookingId']].append(((deck, hold, node_number), cargo['Unit']))
                        pol = self.port_id_to_seq[cargo['POL']]
                        pod = self.port_id_to_seq[cargo['POD']]
                        self.origin_bookings.append(cargo['BookingId'])
                        
                        height_type = 0
                        for i, boundary in enumerate(self.height_type_boundary):
                            if cargo['Height'] > boundary:
                                height_type = i+1

                        self.bookings[cargo['BookingId']] = Booking(cargo['BookingId'], cargo['UnitAEU'], cargo['Unit'], pol, pod, cargo['Height'], cargo['UnitWeight'], cargo['CargoType'], cargo['Length'] if 'Length' in cargo.keys() else 0, cargo['Width'] if 'Width' in cargo.keys() else 0, cargo['Shape'] if 'Shape' in cargo.keys() else 0, height_type)
                        if cargo['BookingId'] not in self.cargo_ids[pol][pod][height_type]:
                            self.cargo_ids[pol][pod][height_type].append(cargo['BookingId'])

                        for port in range(pol, pod):
                            self.node_state[deck][hold][node_number][port][0] = node['LeftAEU']
                            self.node_state[deck][hold][node_number][port][-1].append((cargo['BookingId'], cargo['Unit']))
        
        for cargo in data_dict['Cargoes']:
            # AEU만 확보해놓고, 선적 계획 모두 생성 뒤 마지막에 추가하기
            # 만약 pol이 현재 항보다 앞이라면, 무시
            pol = self.port_id_to_seq[cargo['POL']]
            pod = self.port_id_to_seq[cargo['POD']]
            if pol < self.algorithm_on_port:
                continue

            cargo['BookingId'] = cargo['BookingId'] + '_cargoes' + str(self.algorithm_on_port)
            nodeid = cargo['NodeId']
            deck, hold, node_number = int(nodeid[:-2]), int(nodeid[-2]), ord(nodeid[-1])-65
            self.cargo_state[cargo['BookingId']].append(((deck, hold, node_number), cargo['Unit']))
            self.origin_bookings.append(cargo['BookingId'])

            height_type = 0
            for i, boundary in enumerate(self.height_type_boundary):
                if cargo['Height'] > boundary:
                    height_type = i+1

            self.bookings[cargo['BookingId']] = Booking(cargo['BookingId'], cargo['UnitAEU'], 0, pol, pod, cargo['Height'], cargo['UnitWeight'], cargo['CargoType'] if 'CargoType' in cargo.keys() else None, cargo['Length'] if 'Length' in cargo.keys() else 0, cargo['Width'] if 'Width' in cargo.keys() else 0, cargo['Shape'] if 'Shape' in cargo.keys() else 0, height_type)
            
            for port in range(pol, pod):
                self.node_state[deck][hold][node_number][port][0] -= cargo['UnitAEU'] * cargo['Unit']
                self.node_state[deck][hold][node_number][port][-1].append((cargo['BookingId'], cargo['Unit']))

                       
        

   
    def find_path_to_deck(self, end_deck):
        """
        메인 게이트 램프에서 특정 데크까지의 경로를 추출하는 함수

        - 이 함수는 너비 우선 탐색(BFS) 알고리즘을 사용하여 메인 게이트 노드에서 목표 데크 노드까지의 최단 경로를 찾는다.
        - 목표 데크의 노드이면서, 노드 타입이 'RP'가 아니라면 데크에 도달한 것으로 간주하고, 경로를 반환한다.

        Args:
            end_deck (int): 경로를 찾고자 하는 목표 데크 번호.

        Returns:
            list: 메인 게이트에서 목표 데크까지의 경로를 나타내는 튜플 리스트.
                각 튜플은 (deck, hold, node_number)의 형태로 노드를 나타낸다.

        Example:
            path_to_3rd_deck = find_path_to_deck(3)  # 메인 게이트에서 3번 데크까지의 경로를 찾음.
        """
        visited = [[[False for _ in range(len(self.node_info[i][j]) + 10)] for j in range(len(self.node_info[i]))] for i in range(len(self.node_info))]
        start = (self.main_gate, [self.main_gate])
        visited[self.main_gate[0]][self.main_gate[1]][self.main_gate[2]] = True
        q = deque([start])
        while q:
            node, path = q.popleft()
            if node[0] == end_deck and self.node_info[node[0]][node[1]][node[2]]['NodeType'] != 'RP':
                break

            for e in self.link_adj[node[0]][node[1]][node[2]]:
                if not visited[e[0]][e[1]][e[2]]:
                    visited[e[0]][e[1]][e[2]] = True
                    self.node_info[e[0]][e[1]][e[2]]['path'] = path 
                    q.append((e, path + [e]))
        
        return path

    def set_path_node(self):
        """
        선적 및 하역 작업을 위한 경로 노드를 설정하는 함수.

        - 이 함수는 `find_path_to_deck()` 함수를 사용하여 각 데크에 대해 메인 게이트부터의 경로를 구한다.
        - 해당 경로의 노드들을 `is_path_node` 집합에 추가하여 경로 노드로 등록한다.

        Args:
            None

        Returns:
            None
        """
        for deck in range(1, self.deck_count+1):
            path = self.find_path_to_deck(deck)
            for e in path:
                self.is_path_node.add(e)

    
    def set_distance_to_all_nodes(self):
        """
        모든 노드에 대한 거리 정보를 설정하는 함수.

        - 이 함수는 메인 게이트에서 시작하여 각 노드까지의 거리를 계산하고, 해당 정보를 `node_info` 에 저장한다. 
        - BFS(너비 우선 탐색) 알고리즘을 사용하여 노드를 방문하고, 각 노드에 대해 거리를 계산하여 저장한다.

        Args:
            None

        Returns:
            None
        """
        visited = [[[False for _ in range(len(self.node_info[i][j]) + 10)] for j in range(len(self.node_info[i]))] for i in range(len(self.node_info))]
        q = deque([(self.main_gate, 0, [])])
        visited[self.main_gate[0]][self.main_gate[1]][self.main_gate[2]] = True
        self.node_info[self.main_gate[0]][self.main_gate[1]][self.main_gate[2]]['distance'] = 0
        self.node_info[self.main_gate[0]][self.main_gate[1]][self.main_gate[2]]['path'] = []
        while q:
            v = q.popleft()
            node = v[0]
            distance = v[1]
            path = v[2]
            for i, e in enumerate(self.link_adj[node[0]][node[1]][node[2]]):
                if not visited[e[0]][e[1]][e[2]]:
                    visited[e[0]][e[1]][e[2]] = True
                    self.node_info[e[0]][e[1]][e[2]]['distance'] = distance + self.link_dist[node[0]][node[1]][node[2]][i]
                    q.append((e, distance + self.link_dist[node[0]][node[1]][node[2]][i], path[:] + [node]))
            

    #####################################################
    # ========== Block Generation Part - Start ========== #
    def generate_block(self):
        """
        블록 생성 알고리즘

        - 이 함수는 각 데크에 대한 노드-링크 구조에 대해 적절히 링크를 제거하여 블록을 생성한다. 또한 블록을 설정하는 과정에서, 각 노드에 대한 경로를 `node info` 에 저장한다.

        - 각 경로 노드는 메인 데크 기준으로 위쪽 경로 노드와 아래쪽 경로 노드로 나누어 총 2개의 블록으로 구성한다. 여러 데크의 노드가 섞여 있으므로 `deck count` +1 데크의 블록으로 추가한다.

        - 또한 예외적인 선박의 구조를 해결하기 위해 최종적으로 블록에 속하지 않은 노드들을 마지막 블록으로 만들어 `deck count` +1 데크의 블록으로 추가한다.

        처리 과정:
            - 모든 데크에 대해 반복
                - 더 이상 child node가 없을 때까지 반복
                    - 1. 경로 노드중 'RP' 타입이 아닌 모든 노드를 parent node로 등록한다.
                    - 2. 모든 parent node와 연결된 모든 노드를 child node로 등록한다.
                    - 3. 각 parent node의 child 개수와, child node의 parent 개수를 확인하여 모든 child node를 parent node에 적절히 분배한다.
                    - 4. child node를 parent node가 된다.

        Args:
            None

        Returns:
            None
        """
        before = 1
        temp = []
        visited = [[[False for _ in range(len(self.node_info[i][j]) + 10)] for j in range(len(self.node_info[i]))] for i in range(len(self.node_info))]
        self.block_start = [[] for _ in range(self.deck_count+1)]
        for e in sorted(list(self.is_path_node)) + [(0, 0, 0)]:
            if e[0] != before:
                # set first parent #
                parents = []
                for t in temp:
                    if self.node_info[t[0]][t[1]][t[2]]['NodeType'] != 'RP':
                        parents.append(t)
        
                self.block_start[before] = parents[:]
            

                for parent in parents:
                    visited[parent[0]][parent[1]][parent[2]] = 1

                # 이 while문은 한 데크에 대해서 모든 블럭을 생성하는 while
                # 정확히는 한 데크에 대해서 노드-링크 구조를 형성하는 단계
                # 노드-링크 구조에 따라 [node1, node2, ...]와 같이 구성된 실제 블록을 등록하는 것은 나중의 일
                while True:
                    # set children_of_parent, parents_of_child
                    children = []
                    children_of_parent = defaultdict(list)
                    parents_of_child = defaultdict(list)

                    for parent in parents:
                        for child in self.link_adj[parent[0]][parent[1]][parent[2]]:
                            if not visited[child[0]][child[1]][child[2]] and child[0] == before and child not in self.is_path_node and self.node_info[child[0]][child[1]][child[2]]['NodeType'] != 'RP':    
                                children_of_parent[parent].append(child)
                                parents_of_child[child].append(parent)
                                if child not in children:
                                    children.append(child)
                    #####

                    real_children_count_of_parent = defaultdict(int)
                    new_parents = []
                    if len(children) == 0:
                        break

                    # 이 while은 한 단계에서 children을 parent에 분배하는 단계
                    count = 0
                    while len(children) > 0:
                        for parent, children2 in children_of_parent.items():
                            children_done = []
                            for child in children2:
                                if (len(parents_of_child[child]) == 1 or len(children2) == 1) and child in children:
                                    children_done.append(child)
                                    count += 1
                                    self.block_adj[parent[0]][parent[1]][parent[2]].append(child)
                                    real_children_count_of_parent[parent] += 1
                                    new_parents.append(child)
                                    children.remove(child)

                            for child_done in children_done:
                                parents_of_child[child_done].remove(parent)
                            
                                for parent2 in children_of_parent.keys():
                                    if child_done in children_of_parent[parent2]:
                                        children_of_parent[parent2].remove(child_done)

                    parents = new_parents[:]
                    for parent in parents:
                        visited[parent[0]][parent[1]][parent[2]] = 1

                #####
                before = e[0]
                temp = [e]
                
            else:
                temp.append(e)
            
            if e[0] != 0:
                visited[e[0]][e[1]][e[2]] = True


        # 노드-링크 구조에 따라 [node1, node2, ...]와 같이 구성된 실제 블록을 등록함
        # 또한 등록 과정에서 각 노드의 경로 지정. 
        # 전체 경로 = 내가 속한 block 입구까지의 경로 + block 입구에서 자기 자신까지의 경로
        count = 0
        for starts in self.block_start:
            for root in starts:
                root_path = self.node_info[root[0]][root[1]][root[2]]['path']
                for e in self.block_adj[root[0]][root[1]][root[2]]:
                    temp = [e]
                    self.node_info[e[0]][e[1]][e[2]]['path'] = root_path + [root]
                    q = deque([[e, root_path + [root]]])
                    divide = False
                    while q:
                        v = q.popleft()
                        node = v[0]
                        path = v[1]
                        if len(temp) == 1 and len(self.block_adj[node[0]][node[1]][node[2]]) >= 2:
                            # 만약 블록의 시작부터 두갈래로 나뉜다면 블록을 두 개로 구성하는 것이 더 효율적일 수 있음
                            # 그것을 구현
                            self.is_path_node.add(node)
                            divide = True
                            for e2 in self.block_adj[node[0]][node[1]][node[2]]:
                                temp2 = [e2]
                                self.node_info[e2[0]][e2[1]][e2[2]]['path'] = path + [node]
                                q2 = deque([[e2, path + [node]]])
                                while q2:
                                    v2 = q2.popleft()
                                    node2 = v2[0]
                                    path2 = v2[1]
                                    for e3 in self.block_adj[node2[0]][node2[1]][node2[2]]:
                                        temp2.append(e3)
                                        self.node_info[e3[0]][e3[1]][e3[2]]['path'] = path2 + [node2]
                                        q2.append([e3, self.node_info[e3[0]][e3[1]][e3[2]]['path']])
                                
                                self.block[root[0]].append(temp2[::-1])
                        else:    
                            for e2 in self.block_adj[node[0]][node[1]][node[2]]:
                                temp.append(e2)
                                self.node_info[e2[0]][e2[1]][e2[2]]['path'] = path + [node]
                                q.append([e2, self.node_info[e2[0]][e2[1]][e2[2]]['path']])
                                
                    if divide == False:
                        self.block[root[0]].append(temp[::-1])
        

        # 경로로 쓰이는 노드들 중 램프노드가 아닌 노드들을 메인게이트 기준 위 아래로 나누어 마지막 블록 세트로 등록
        self.block[self.deck_count+1] = [[], []]
        for e in sorted(list(self.is_path_node)):
            if e[0] >= self.main_gate[0]:
                self.block[self.deck_count+1][0].append(e)
            else:
                self.block[self.deck_count+1][1].append(e)
        self.block[self.deck_count+1][0] = self.block[self.deck_count+1][0][::-1]
        

        ########################################################
        # 혹시라도 블록에 속하지 못한 노드가 있는지 확인 후 마지막 블록으로 등록 #
        last_block = []
        for node in self.valid_nodes:
            find = False
            for deck in range(1, self.deck_count+2):
                for block in self.block[deck]:
                    if node in block:
                        find = True
            if find == False:
                last_block.append(node)

        self.block[self.deck_count+1].append(last_block)
        ########################################################
        

        ####################
        # 블록의 용량 정보 확인 #
        self.blocks_capacity = [[] for _ in range(len(self.block))]
        total_capacity = 0
        for deck in range(1, self.deck_count+2):
            # print()
            # print(deck)
            for i, block in enumerate(self.block[deck]):
                # print(block)
                block_capacity = 0
                for node in block:
                    block_capacity += self.node_info[node[0]][node[1]][node[2]]['NodeAEU']
                self.blocks_capacity[deck].append(block_capacity)
                total_capacity += block_capacity

            # print(deck, self.blocks_capacity[deck], sep=' ', end=' ')
            try:
                for height_step in self.vessels[deck].height_steps:
                    # print('{:.2f}'.format(float(height_step['Height'])), end=' ')
                    pass
            except:
                pass
            # print()
        # 블록의 용량 정보 확인 #
        ####################
    
    def get_cover_type(self, height):
        """
        주어진 높이에 따라 수용 가능 height_type을 반환

        - 주어진 높이가 특정 화물 타입의 경계값을 초과하는지 여부를 판단하여, 해당 높이에 수용 가능한 화물 타입의 인덱스를 반환한다.

        Args:
            height (float): 검증할 높이. 화물 타입의 경계값과 비교한다.

        Returns:
            int: 주어진 높이에 수용 가능한 화물 타입+1의 인덱스.
        
        Example:
            cover_type = get_cover_type(2.2)\n
            # cover_type이 2일 경우 height type이 0 또는 1인 화물만 수용 가능
        """
        cover_type = 0
        for i, boundary in enumerate(self.height_type_boundary):
            if boundary <= 2.3:
                gap = 0.049
            else:
                gap = 0.099
            if not (height >= boundary + gap):
                cover_type = i
                break
        return cover_type
    
    def set_block_type(self):
        """
        블록의 cover type을 설정한다.

        - 블록의 모든 노드를 확인하여 선박이 가지는 모든 종류의 height를 확인한다. 
        - 화물의 height type을 결정할 `height_type_boundary` 변수에 값을 할당한다.

        - 블록 내 최대 높이를 가지는 노드에 따라 블록의 cover type을 결정하고, 이를 통해 `blocks_for_height_type` 변수에 각 블록을 할당한다.

        Args:
            None

        Returns:
            None
        """
        height_type_boundary = set()
        for deck in range(1, self.deck_count+2):
            for block in self.block[deck]:
                for node in block:
                    for port in range(1, len(self.ports)):
                        node_height = self.node_state[node[0]][node[1]][node[2]][port][1]
                        # if node_height < 1.8:
                        #     print(node)
                        if node_height > 0.1:
                            if node_height <= 2.3:
                                boundary = node_height - 0.05
                            else:
                                boundary = node_height - 0.1
                            height_type_boundary.add(round(boundary, 2))

        self.height_type_boundary = sorted(list(height_type_boundary)) + [100]
        print(self.height_type_boundary) 

        self.blocks_for_height_type = [[[[] for _ in range(len(self.height_type_boundary))] for _ in range(len(self.ports))] for _ in range(len(self.ports))]
        for pol in range(1, len(self.ports)-1):
            for pod in range(pol+1, len(self.ports)):
                for deck in range(1, self.deck_count+2):
                    for i, block in enumerate(self.block[deck]):
                        max_height_of_block = 0
                        for node in block:
                            for port in range(pol, pod):
                                node_height = self.node_state[node[0]][node[1]][node[2]][port][1]
                                if node_height > max_height_of_block:
                                    max_height_of_block = node_height
                        
                        block_cover_type = self.get_cover_type(max_height_of_block)
                        if block_cover_type >= 1:
                            self.blocks_for_height_type[pol][pod][block_cover_type-1].append((deck, i, self.blocks_capacity[deck][i]))

        for pol in range(1, len(self.ports)-1):
            for pod in range(pol+1, len(self.ports)):
                for height_type in range(len(self.height_type_boundary)-2, -1, -1):
                    self.blocks_for_height_type[pol][pod][height_type].extend(self.blocks_for_height_type[pol][pod][height_type+1])
    # ========= Block Generation Part - End ========= #
    ###################################################

    def height_type_to_priority_type(self, height_type):
        """
        주어진 높이 타입을 우선순위 타입으로 변환한다.

        Args:
            height_type (float): 변환할 높이 타입.

        Returns:
            int: 높이 타입에 해당하는 우선순위 타입의 인덱스. 
                주어진 높이 타입이 우선순위 타입 경계보다 작거나 같을 경우 해당 인덱스를 반환한다..
                만약 모든 우선순위 타입 경계를 초과하는 경우, 마지막 인덱스를 반환한다.
        """
        for pi, priority_type_boundary in enumerate(self.priority_type_boundary):
            if height_type <= priority_type_boundary:
                return pi
            
    def set_priorities(self):
        """
        알고리즘 실행 전 필요한 변수들을 초기화한다.

        - 이 함수는 선적 계획 대상 화물을 선택할 priority를 초기화한다.
        - 또한 각 (pol, pod, height_tpye) 에 대해 `cargo_ids`, `cargo_aeu`, `cargo_unit` 변수를 초기화한다.
        - 화물간의 부모 자식 관계를 통해 `parent_count` 와 `child_cargo` 변수를 초기화한다.

        Args:
            None

        Returns:
            None
        """
    
        for k, v in self.bookings.items():
            if k not in self.origin_bookings:
                booking = v
                self.cargo_ids[booking.pol][booking.pod][booking.height_type].append(k)
                self.cargo_aeu[booking.pol][booking.pod][booking.height_type] += booking.unit * booking.unit_aeu
                self.cargo_unit[booking.pol][booking.pod][booking.height_type] += booking.unit
        
        
        for i in range(len(self.ports)):
            for j in range(i+1, len(self.ports)+1):
                for height_type in range(len(self.height_type_boundary)):
                    if self.cargo_aeu[i][j][height_type] != 0:
                        for i2 in range(i, j+1):
                            for j2 in range(i2+1, j+1):

                                self.priority[i][j][self.height_type_to_priority_type(height_type)] += self.cargo_aeu[i2][j2][height_type]
                                if i2 == i and j2 == j:
                                    continue
                                else:
                                    if np.sum(self.cargo_aeu[i2][j2]) != 0:
                                        self.parent_count[i2][j2] += 1
                                        self.child_cargo[i][j][height_type].append((i2, j2))

        # 화물 예약 표 출력 #
        # print("{:2d}".format(0), ':', end=' ')
        # for pod in range(1, len(self.ports)):
        #     print("{:4d}".format(pod), end=' ')
        # print()

        # for pol in range(1, len(self.ports)):
        #     print("{:2d}".format(pol), ':', end=' ')
        #     for pod in range(1, len(self.ports)):
        #         print("{:4d}".format(int(sum(self.cargo_unit[pol][pod][:]))), end=' ')
        #     print()
        # 화물 예약 표 출력 #
    
    def set_heap(self):
        """
        선적 계획 대상 화물을 선택하기 위한 힙을 구성하여 반환한다.

        - 기본적으로 priority를 기준으로 선적 계획 대상 화물을 선택한다.
        - 하지만 height type별 남은 화물과 여유 공간 간의 비율을 계산하여, 비율이 특정 값보다 높은 height type이 있다면 해당 height type의 화물을 우선적으로 선적 계획한다.
        - 만약 선택된 height type의 모든 화물들이 부모 화물이 존재해 선택이 불가능하다면 우선 순위만 고려해 선적 계획 대상 화물을 선택한다.

        Args:
            None

        Returns:
            list: 선적할 화물 정보가 포함된 heap, 각 요소는 (-priority, (pol, pod, height_type)) 이다.
        """
        max_proportion = 0
        target_height_type = 0
        for height_type in range(len(self.height_type_boundary)):
            for port in range(len(self.ports)):
                left_container_aeu = self.left_container_aeu[port][height_type]
                if left_container_aeu <= 0.1:
                    continue
                left_cargo_aeu = self.left_cargo_aeu[port][height_type]
                proportion = (left_cargo_aeu + 20) / left_container_aeu
                if proportion > max_proportion:
                    max_proportion = proportion
                    target_height_type = height_type
        
        heap = []
        # 만약 공간이 많이 부족한 height_type이 있다면 특정 height_type의 화물만 선택
        if max_proportion >= 0.85:
            for i in range(len(self.ports)):
                for j in range(i+1, len(self.ports)+1):
                    for height_type in range(len(self.height_type_boundary)):
                        if height_type != target_height_type:
                            continue
                        if (self.parent_count[i][j] == 0 and self.cargo_aeu[i][j][height_type] != 0 and not self.visited_polpod[i][j][height_type]):
                            heapq.heappush(heap, (-self.priority[i][j][self.height_type_to_priority_type(height_type)], (i, j, height_type)))

        # 만약 부모 화물이 있어서 특정 height_type을 고르지 못했다면, priority만 고려하여 선택
        if heap == []:
            for i in range(len(self.ports)):
                for j in range(i+1, len(self.ports)+1):
                    for height_type in range(len(self.height_type_boundary)):
                        if (self.parent_count[i][j] == 0 and self.cargo_aeu[i][j][height_type] != 0 and not self.visited_polpod[i][j][height_type]):
                            heapq.heappush(heap, (-self.priority[i][j][self.height_type_to_priority_type(height_type)], (i, j, height_type)))
        
        return heap
    
    def select_cargo_at_final(self):
        """
        재취급 없이 선적하는 것에 실패한 경우, finalize_planning 함수에서 남은 화물들을 모두 선적한다.
        이 때 선적할 화물을 선택하는 함수이다. (`set_heap` 과 같은 역할)

        - 화물을 선택할 때는 높은 height type 부터 우선적으로 선택한다.
        - 동일한 height type일 경우 pol, pod의 차이가 최소인 화물을 선택합니다. (자식 우선 보장)

        Args:
            None

        Returns:
            list: 선택된 화물의 [pol, pod, height_type]
        """
        max_height_type = 0
        min_gap = 1000000
        selected_cargo = [0, 0, 0]
        for i in range(len(self.ports)):
            for j in range(i+1, len(self.ports)+1):
                for height_type in range(len(self.height_type_boundary)):
                    if self.cargo_unit[i][j][height_type] > 0:
                        if height_type > max_height_type:
                            max_height_type = height_type
                            min_gap = j-i
                            selected_cargo = [i, j, height_type]
                        elif height_type == max_height_type and j-i < min_gap:
                            min_gap = j-i
                            selected_cargo = [i, j, height_type]
        return selected_cargo
    

    def set_left_cargo_aeu(self):
        """
        백트래킹을 위해 항별 남은 화물 양을 추적한다.

        Args:
            None

        Returns:
            None
        """
        self.left_cargo_aeu = np.zeros(shape=(len(self.ports), len(self.height_type_boundary)))
        for booking_id, booking in self.bookings.items():
            if booking_id not in self.origin_bookings:
                height_type = 0
                for i, boundary in enumerate(self.height_type_boundary):
                    if booking.height > boundary:
                        height_type = i+1
                
                for height_type in range(len(self.height_type_boundary)):
                    if booking.height <= self.height_type_boundary[height_type]:
                        self.left_cargo_aeu[booking.pol:booking.pod, height_type] += booking.unit_aeu * booking.unit
                        break


    def set_left_container_aeu(self):
        """
        백트래킹을 위해 항별 남은 여유 공간을 추적한다.

        Args:
            None

        Returns:
            None
        """
        for deck in range(1, self.deck_count+2):
            for block in self.block[deck]:
                for node in block:
                    for port in range(1, len(self.ports)):
                        height = float(self.node_state[node[0]][node[1]][node[2]][port][1])
                        node_cover_type = self.get_cover_type(height)
                        self.left_container_aeu[port, :node_cover_type] += self.node_state[node[0]][node[1]][node[2]][port][0]
    

    def show_capacity(self):
        """
        각 항에서 남은 선적해야 할 화물과 남은 여유 공간을 확인하는 함수
        """
        print("Maximum Cargo Aeu exists on ship simultaneously for each port.")
        print('    ', end='')
        for boundary in self.height_type_boundary:
            print('<={:.2f}'.format(boundary), sep='', end='  ')
        print()
        for port in range(1, len(self.ports)):
            print('{:2d}'.format(port), end=' [')
            for e in self.left_cargo_aeu[port]:
                print('{:7.2f}'.format(abs(e)), end=' ') 
            print('] <-- 이건 각 Height Type별 화물\n   [', end='')
            for i in range(len(self.left_cargo_aeu[port])):
                print('{:7.2f}'.format(abs(sum(self.left_cargo_aeu[port][i:]))), end=' ')
            print('] <-- 이건 각 Height Type 이상 화물, 3행이 2행보다 커야함\n   [', end='')
            for e in self.left_container_aeu[port]:
                print('{:7.2f}'.format(e), end=' ') 
            print(']\n')
            

    def bookings_to_polpod(self, bookings):
        result = []
        for booking in bookings:
            result.append((booking.pol, booking.pod))
        return result

    #########################################################
    # ========== Make Load Planning Part - Start ========== #
    def plan_cargo(self, booking, block, type) -> int: # 남은 화물 개수  
        """
        특정 booking을 block에 선적하는 함수

        내부 함수:
            find_cargo_in_block():
                한 블럭에서 어느 노드까지 차있는지 확인하고, 마지막으로 화물이 선적된 노드의 인덱스를 반환하는 함수

                Args:
                    None

                Returns:
                    int: 화물이 선적된 마지막 노드의 인덱스. 화물이 없는 경우 -1을 반환

            load_to_block(s, block, booking, total_unit) -> int:
                특정 booking을 total_unit개만큼 block의 s번째 노드부터 선적하는 함수

                Args:
                    s (int): 선적을 시작할 블록의 인덱스
                    block (List[Tuple[int, int, int]]): 화물이 선적될 블록의 노드들
                    booking (Booking): 선적할 화물 예약 정보
                    total_unit (int): 선적할 총 화물 수량

                Returns:
                    int: 선적 후 남은 화물의 개수
                    - return 0이라면 booking을 모두 이 block에 선적 완료했다는 뜻
            

        Args:
            booking (Booking): 선적할 화물 예약 정보
            block (List[Tuple[int, int, int]]): 화물이 선적될 블록의 노드들
            type (int): 블록 유형을 나타내는 정수
            - type은 block이 경로 노드로 구성된 block인지 아닌지, 재취급을 고려하는지 고려하지 않는지로 총 4가지 type을

        Returns:
            int: booking을 block에 선적한 후 남은 화물의 개수
        """                           
        def find_cargo_in_block():
            s = -1
            for i in range(len(block)-1, -1, -1):
                node = block[i]
                for port in range(booking.pol, booking.pod):
                    if len(self.node_state[node[0]][node[1]][node[2]][port][-1]) != 0:
                        s = i
                        break
                if s != -1:
                    break
            return s

        def load_to_block(s, block, booking, total_unit) -> int: # 남은 화물 개수
            for i in range(s, len(block)):
                node = block[i]
                
                # 노드 높이 체크
                # pol부터 pod까지 모든 노드에 대해서 height가 더 커야함
                # 현재는 의미없지만 각 항마다 노드의 높이가 달라질 수도 있음
                min_height = 100
                max_height = 0
                for port in range(booking.pol, booking.pod):
                    node_height = self.node_state[node[0]][node[1]][node[2]][port][1]
                    if node_height < min_height:
                        min_height = node_height
                    if node_height > max_height:
                        max_height = node_height

                node_height = min_height
                if booking.height <= 2.3:
                    if node_height < booking.height+0.05: 
                        continue
                else:
                    if node_height < booking.height+0.1:
                        continue


                # 노드 용량 체크
                # pol부터 pod까지 모든 항에서 공간이 있어야 선적 가능함.
                min_capacity = 100000000
                max_capacity = 0
                for port in range(booking.pol, booking.pod):
                    min_capacity = min(min_capacity, self.node_state[node[0]][node[1]][node[2]][port][0])
                    max_capacity = max(max_capacity, self.node_state[node[0]][node[1]][node[2]][port][0])
                
                capacity = min_capacity
                if type == USE_PASSBYRATE_PATH_NODE_LOAD: # node pass by rate를 사용하는 경우 논리적 capacity 조정 필요
                    capacity -= self.node_info[node[0]][node[1]][node[2]]['NodeAEU'] * ((100-self.node_pass_by_rate)/100)
                
                unit_count = int(min(capacity//booking.unit_aeu, total_unit))
                if unit_count > 0:
                    for port in range(booking.pol, booking.pod):

                        self.node_state[node[0]][node[1]][node[2]][port][0] -= unit_count * booking.unit_aeu
                        self.node_state[node[0]][node[1]][node[2]][port][-1].append((booking.booking_id, unit_count))

                        self.left_cargo_aeu[port, booking.height_type] -= unit_count * booking.unit_aeu

                        node_cover_type = self.get_cover_type(self.node_state[node[0]][node[1]][node[2]][port][1])
                        self.left_container_aeu[port, :node_cover_type] -= unit_count * booking.unit_aeu

                    self.cargo_state[booking.booking_id].append((node, unit_count))
                    total_unit -= unit_count

                if total_unit == 0:
                    break
            return total_unit

        total_unit = int(booking.unit)
        if type == NORMAL_NODE_LOAD:
            # 모든 시간 차원의 블럭 돌면서 자신의 부모인지 판단
            for node in block:
                for port in range(booking.pol, booking.pod):
                    for booking2_id_unit_count in self.node_state[node[0]][node[1]][node[2]][port][-1]:
                        # 꼬여있는 화물이라면 바로 리턴
                        booking2 = self.bookings[booking2_id_unit_count[0]]
                        if booking2.pol > booking.pol or booking2.pod < booking.pod:
                            return total_unit
                        
            # 모든 시간 차원의 블럭을 입구(구석X)부터 확인, 처음으로 뭔가가 선적된 노드가 발견된다면 그곳부터 채우면 됨
            # s = 블럭에서 입구 기준 처음으로 뭔가가 선적된 노드
            s = find_cargo_in_block()
            if s == -1:
                s = 0

            # 이제 s번째 노드부터 화물을 선적하자.
            total_unit = load_to_block(s, block, booking, total_unit)

        elif type == USE_PASSBYRATE_PATH_NODE_LOAD or type == FINALIZE_PATH_NODE_LOAD:
            # 경로 노드기때문에 블록의 처음부터 선적
            total_unit = load_to_block(0, block, booking, total_unit)
        
        elif type == FINALIZE_NORMAL_NODE_LOAD: 
            # 계획 마무리 단계에서 마지막까지 선적되지 못한 화물을 재취급을 고려하지 않고 남는 공간에 모두 선적
            s = find_cargo_in_block()
            total_unit = load_to_block(s, block, booking, total_unit)

        return total_unit


    def clear_bookings(self, pol, pod, height_type, block):
        """
        백트래킹에서 부모 노드로 되돌아갈 때, 선적했던 화물의 상태를 원래 상태로 복원하는 함수.
        
        특정 블록과 특정 (pol, pod, height) 쌍에 대해 동작하며, 다음의 변수를 되돌린다:
        - self.node_state
        - self.priority
        - self.cargo_unit
        - self.cargo_state
        - self.left_container_aeu
        - self.left_cargo_aeu

        Args:
            pol (int): 화물 선적항
            pod (int): 화물 하역항
            height_type (int): 화물의 높이 유형
            block (list): 현재 처리 중인 블록

        Returns:
            None
        """
        booking_ids = self.cargo_ids[pol][pod][height_type]
        for booking_id in booking_ids:
            booking = self.bookings[booking_id]
            remove_list = []
            for v in self.cargo_state[booking.booking_id]:
                node = v[0]
                if node not in block:
                    continue
                remove_list.append(v)
                unit_count = v[1]
                
                self.priority[pol][pod][self.height_type_to_priority_type(height_type)] += unit_count * booking.unit_aeu
                self.cargo_unit[pol][pod][height_type] += unit_count

                self.left_cargo_aeu[pol:pod, height_type] += unit_count * booking.unit_aeu

                for port in range(pol, pod):
                    node_cover_type = self.get_cover_type(self.node_state[node[0]][node[1]][node[2]][port][1])
                    self.left_container_aeu[port, :node_cover_type] += unit_count * booking.unit_aeu

                    self.node_state[node[0]][node[1]][node[2]][port][0] += unit_count * booking.unit_aeu
                    self.node_state[node[0]][node[1]][node[2]][port][-1].remove((booking_id, unit_count))
                
                self.bookings[booking_id].unit += unit_count
            
            for remove_element in remove_list:
                self.cargo_state[booking.booking_id].remove(remove_element)

    def check_failure(self):
        """
        백트래킹 트리에서 실패를 조기에 탐지하는 함수

        - 이 함수는 현재 남아있는 공간과 남은 화물의 수를 비교하여, 공간이 부족한 경우(실패)를 감지한다.

        Args:
            None

        Returns:
            bool: 
                - True: 실패 (남아있는 공간보다 남은 화물이 더 많음)
                - False: 실패하지 않음 (남아있는 공간이 충분함)
        """

        # 처음부터 남아있는 공간보다 남은 화물이 많다면 계획은 무조건 실패할 것임
        # 일단은 실패를 감지하지 않도록 구성
        # 주석 해제하면 정상적으로 동작 #
        # for port in range(len(self.ports)):
        #     for height_type in range(len(self.left_container_aeu[port])):
        #         # print(port, height_type, self.left_container_aeu[port][height_type], sum(self.left_cargo_aeu[port][height_type:]))
        #         if self.left_container_aeu[port][height_type] < sum(self.left_cargo_aeu[port][height_type:]):
        #             return True # 실패
        # 주석 해제하면 정상적으로 동작 #
        return False # 실패하지 않음


    def make_load_plan(self, heap, depth=0):
        """
        백트래킹 로직을 구현하여 선적 계획을 수립하는 함수

        - 이 함수는 주어진 우선순위에 따라 화물을 선택하고, 선적을 시도하여 성공 여부를 판단한다.
        - 만약 heap이 비었다면 선적이 성공한 것으로 간주한다.

        - 백트래킹중 가장 많이 선적에 성공한 계획은 local_* 변수에 저장한다.

        Args:
            heap (list): 선적할 화물의 `priority` 를 기준으로 한 heap
            depth (int, optional): 현재 백트래킹 깊이. 기본값은 0으로 설정

        Returns:
            bool: 
                - True: 선적 성공 (모든 화물이 성공적으로 재취급 없이 선적됨)
                - False: 선적 실패 (화물을 재취급 없이 선적할 수 없음)
        """

        if time.time() - self.start_time >= self.planning_deadline:
            return False
        self.backtrack_times += 1
        # 실패 초기 탐지 #
        failure = self.check_failure()
        if failure:
            return False
        
        # 가장 좋았던 선적 계획을 저장 #
        remaining_unit = int(np.sum(self.cargo_unit))
        if remaining_unit < self.min_remaining_unit:
            self.local_bookings = copy.deepcopy(self.bookings)
            self.local_cargo_aeu = copy.deepcopy(self.cargo_aeu)
            self.local_visited_polpod = copy.deepcopy(self.visited_polpod)
            self.local_priority = copy.deepcopy(self.priority)
            self.local_node_state = copy.deepcopy(self.node_state)
            self.local_cargo_state = copy.deepcopy(self.cargo_state)
            self.local_parent_count = copy.deepcopy(self.parent_count)
            self.local_cargo_unit = copy.deepcopy(self.cargo_unit)
            self.local_left_cargo_aeu = copy.deepcopy(self.left_cargo_aeu)
            self.local_left_container_aeu = copy.deepcopy(self.left_container_aeu)
            self.min_remaining_unit = remaining_unit

        # 선적 대상 화물을 선택함 #
        try:
            v = heapq.heappop(heap)
        except Exception as e:
            return True
        
        # 선적 대상 화물은 (pol, pod, height_type) 으로 구성
        pol, pod, height_type = v[1][0], v[1][1], v[1][2]
        booking_ids = self.cargo_ids[pol][pod][height_type]

        # 선적 가능 블록들을 돌면서 선적
        for block_index in self.blocks_for_height_type[pol][pod][height_type]:
            block = self.block[block_index[0]][block_index[1]]

            next_block = False # block에 아무것도 선적하지 못했다면 백트래킹의 다음 노드로 이동하지 않고, 다음 block에 선적해봐야 함
            # 블록에 하나라도 선적한다면 next_block은 False로 유지되고, 하나도 선적하지 못한다면 True로 바껴 다음 block으로 넘어감
            block_load_unit = 0
            for booking_id in booking_ids:
                booking = self.bookings[booking_id]
                if booking.unit == 0:
                    continue

                before_unit = booking.unit

                if block_index[0] != self.deck_count+1: # 마지막 블록이 아니라면 (마지막 블록은 경로 노드들로 이루어지니까)
                    remainder = self.plan_cargo(booking, block, NORMAL_NODE_LOAD)
                elif self.use_node_pass_by_rate: # 마지막 블록이고, PASSBYRATE를 사용한다면 (경로 노드라면 PASSBYRATE를 사용하는지에 따라 선적 여부가 결정)
                    remainder = self.plan_cargo(booking, block, USE_PASSBYRATE_PATH_NODE_LOAD)
                
                self.bookings[booking_id].unit = remainder
                booking_load_unit = before_unit - remainder # 블록에 선적 성공한 화물 개수
                block_load_unit += booking_load_unit

                self.cargo_unit[pol][pod][height_type] -= booking_load_unit
                self.priority[pol][pod][self.height_type_to_priority_type(height_type)] -= booking_load_unit * booking.unit_aeu
                if booking_load_unit == 0:
                    if block_load_unit == 0:
                        next_block = True
                    break

            if next_block == False: # 블럭에 뭐라도 선적이 됐을 경우, 새로운 백트래킹 노드로 이동해야 함. 한 블럭을 채운 뒤에는 선적 대상 화물을 새롭게 뽑아야 하기 때문
                if self.cargo_unit[pol][pod][height_type] == 0: # 모두 선적했을 경우
                    # child들의 parent_count를 하나씩 줄여줘야함
                    self.visited_polpod[pol][pod][height_type] = True
                    self.parent_count[pol:, :pod+1] -= 1
                    self.parent_count[pol][pod] += 1

                heap2 = self.set_heap()

                # 다음 백트래킹 노드로 ㄱㄱ
                result = self.make_load_plan(heap2, depth+1)
                if result:
                    return result
                
                if self.cargo_unit[pol][pod][height_type] == 0:
                    self.visited_polpod[pol][pod][height_type] = False
                    self.parent_count[pol:, :pod+1] += 1
                    self.parent_count[pol][pod] -= 1
                self.clear_bookings(pol, pod, height_type, block)
        return False
    
    def finalize_planning(self):
        """
        재취급 없이 화물을 선적하는 것에 실패한 경우 호출되는 함수

        - 백트래킹 중 가장 많은 화물을 선적한 계획을 바탕으로, 남은 공간들에 대해 재취급을 고려하지 않고 가능한 모든 화물을 선적한다.

        - 주요 흐름:
            1. 이전에 저장된 상태를 복원한다.\n
            2. 최종 선적 대상을 선택하고 각 블록에 화물을 선적 시도한다.\n
            3. 블록에 여러 높이가 섞여 있을 경우를 고려하여 빈 노드를 찾아 화물을 선적한다.\n
            4. 최종적으로 선적하지 못한 화물이 있다면 실패한 화물 목록에 추가한다.

        Args:
            None

        Returns:
            None
        """
        self.bookings = copy.deepcopy(self.local_bookings)
        self.cargo_aeu = copy.deepcopy(self.local_cargo_aeu)
        self.visited_polpod = copy.deepcopy(self.local_visited_polpod)
        self.priority = copy.deepcopy(self.local_priority)
        self.node_state = copy.deepcopy(self.local_node_state)
        self.cargo_state = copy.deepcopy(self.local_cargo_state)
        self.parent_count = copy.deepcopy(self.local_parent_count)        
        self.cargo_unit = copy.deepcopy(self.local_cargo_unit)
        self.left_cargo_aeu = copy.deepcopy(self.local_left_cargo_aeu)
        self.left_container_aeu = copy.deepcopy(self.local_left_container_aeu)

        # self.show_capacity()
        while True:
            selected_cargo = self.select_cargo_at_final()
            if selected_cargo == [0, 0, 0]:
                break
            
            pol, pod, height_type = selected_cargo[0], selected_cargo[1], selected_cargo[2]
            booking_ids = self.cargo_ids[pol][pod][height_type]

            for block_index in self.blocks_for_height_type[pol][pod][height_type]:
                block = self.block[block_index[0]][block_index[1]]

                for booking_id in booking_ids:
                    booking = self.bookings[booking_id]
                    if booking.unit == 0:
                        continue

                    before_unit = booking.unit
                    if block_index[0] != self.deck_count+1: # 경로 노드가 아니라면
                        remainder = self.plan_cargo(booking, block, FINALIZE_NORMAL_NODE_LOAD)
                    else:
                        remainder = self.plan_cargo(booking, block, FINALIZE_PATH_NODE_LOAD)

                    self.bookings[booking_id].unit = remainder
                    booking_load_unit = before_unit - remainder # 블록에 선적 성공한 화물 개수

                    self.cargo_unit[pol][pod][height_type] -= booking_load_unit

                    if self.cargo_unit[pol][pod][height_type] == 0:
                        break
                if self.cargo_unit[pol][pod][height_type] == 0:
                    break
            
            if self.cargo_unit[pol][pod][height_type] != 0:
                # 한 블럭에 여러 높이가 섞여 있다면 블록 중간에 빈 노드가 있을 수 있음.
                # 그 노드들만 찾아서 선적시켜주자!
                block_for_fail_cargo = [] # 실제 블록처럼 연결된 구성이 아님, 단지 선적을 위한 노드들의 리스트일뿐
                for deck in range(1, self.deck_count+2):
                    for block in self.block[deck]:
                        for node in block:
                            for port in range(pol, pod):
                                if len(self.node_state[node[0]][node[1]][node[2]][port][-1]) == 0 and self.node_state[node[0]][node[1]][node[2]][port][1] >= (0.1 if height_type == 0 else self.height_type_boundary[height_type-1]) :
                                    if port == pod-1:
                                        block_for_fail_cargo.append(node)
                                else:
                                    break

                for booking_id in booking_ids:
                    booking = self.bookings[booking_id]
                    if booking.unit == 0:
                        continue

                    before_unit = booking.unit
                    remainder = self.plan_cargo(booking, block_for_fail_cargo, FINALIZE_PATH_NODE_LOAD)
                    self.bookings[booking_id].unit = remainder
                    booking_load_unit = before_unit - remainder # 블록에 선적 성공한 화물 개수

                    self.cargo_unit[pol][pod][height_type] -= booking_load_unit

                    if self.cargo_unit[pol][pod][height_type] == 0:
                        break

                
                # 실패 화물들
                if self.cargo_unit[pol][pod][height_type] != 0:
                    print("Fail Cargo : ", pol, pod, height_type)
                    print(self.cargo_unit[pol][pod][height_type])
                    self.cargo_unit[pol][pod][height_type] = 0
                    booking_ids = self.cargo_ids[pol][pod][height_type]

                    for booking_id in booking_ids:
                        booking = self.bookings[booking_id]
                        if booking.unit != 0:
                            self.fail_cargo_data[booking.pol].append(booking)

    def add_existing_cargoes(self):
        data_dict = json.load(open(self.input_file_full_link, 'r'))
        for cargo in data_dict['Cargoes']:
            # AEU만 확보해놓고, 선적 계획 모두 생성 뒤 마지막에 추가하기
            # 만약 pol이 현재 항보다 앞이라면, 무시
            pol = self.port_id_to_seq[cargo['POL']]
            pod = self.port_id_to_seq[cargo['POD']]
            if pol < self.algorithm_on_port:
                continue

            cargo['BookingId'] = cargo['BookingId'] + '_cargoes' + str(self.algorithm_on_port)

            height_type = 0
            for i, boundary in enumerate(self.height_type_boundary):
                if cargo['Height'] > boundary:
                    height_type = i+1

            if cargo['BookingId'] not in self.cargo_ids[pol][pod][height_type]:
                self.cargo_ids[pol][pod][height_type].append(cargo['BookingId'])

    # ========== Make Load Planning Part - End ========== #
    #######################################################



    #################################################
    # ========== Simulation Part - Start ========== #
    def simulation(self):
        """
        생성된 선적 계획을 통해 화물의 선적 및 하역 시뮬레이션을 수행하는 함수

        - 이 함수는 지정된 포트에서 시작하여 모든 포트에 대해 선적 및 하역 작업을 수행한다.
        - 각 포트에서 하역 작업을 수행하고, 이후 선적 작업을 진행한다.
        - 또한 각 하역 작업의 결과와 선적 작업의 결과를 json 파일로 저장한다.
        - 만약 하역 과정에서 재취급이 발생하면, 시뮬레이션을 중지하고 해당 정보를 반환한다.

        Args:
            None

        Returns:
            tuple: (port, rehandling_cargo_list)
                - port (int): 재취급이 발생한 포트 번호 또는 100
                - rehandling_cargo_list (list): 재취급 화물 목록, 하역 작업이 없으면 빈 리스트
        """
        bookings_load = []
        bookings_unload = []
        
        for port in range(self.algorithm_on_port, len(self.ports)):
            self.total_rehandling_cargo_dict = defaultdict(list)
            self.total_rehandling_cargo_list = []
            new_bookings_unload = []
            if port != self.algorithm_on_port:
                new_bookings_unload, unload_result = self.unload_simulation(port)
                bookings_unload.extend(new_bookings_unload)

            if len(self.total_rehandling_cargo_list) > 0:
                # 재취급이 일어난다면 일단 하역 순서를 unload test에 저장
                self.unload_order = self.get_bookings_order(new_bookings_unload, 0)
                unload_result = self.set_result_order(unload_result, UNLOAD)
                with open(self.output_directory + '/' + '{}_unload_test.json'.format(port), 'w', encoding='utf-8') as f:
                    json.dump(unload_result, f, ensure_ascii=False, indent=2)
            
                return port, self.total_rehandling_cargo_list

            new_bookings_load, load_result = self.load_simulation(port)
            
            bookings_load.extend(new_bookings_load)

            self.unload_order = self.get_bookings_order(new_bookings_unload, 0)
            

            if port != self.algorithm_on_port:
                unload_result = self.set_result_order(unload_result, UNLOAD)

            self.load_order = self.get_bookings_order(new_bookings_load, 1)
            load_result = self.set_result_order(load_result, LOAD)


            if port != self.algorithm_on_port:
                with open(self.output_directory + '/' + '{}_unload_test.json'.format(port), 'w', encoding='utf-8') as f:
                    json.dump(unload_result, f, ensure_ascii=False, indent=2)
            elif port == self.algorithm_on_port and port != 1:
                self.append_unload_order()

            with open(self.output_directory + '/' + '{}_load_test.json'.format(port), 'w', encoding='utf-8') as f:
                json.dump(load_result, f, ensure_ascii=False, indent=2)

        return 100, []

    def get_bookings_order(self, booking_ids, type):
        """
        해당 항에서 화물의 선적 순서 또는 하역 순서를 구하는 함수

        - 선적(또는 하역) 순서를 구하는 방법
            - 먼저 총 선적(또는 하역)할 화물은 다음과 같다.
                - 해당 항에서 선적(또는 하역)할 화물
                - 하역시 발생하는 재취급 화물
                - 선적시 발생하는 재취급 화물
            - 위 모든 화물들에 대해 깊은 순서로 정렬한다. (입구와 가까운 화물이 작은 인덱스를 가진다.)
            - 정렬된 화물 순서 그대로는 하역 순서이고, 뒤집으면 선적 순서가 된다.

        Args:
            booking_ids (list): 선적(또는 하역)할 화물의 Booking Id의 리스트
            type (int): 작업 유형 (0은 하역, 1은 선적을 나타냄)

        Return:
            None
        """
        unit_count = [[[0 for _ in range(len(self.node_info[i][j]) + 10)] for j in range(len(self.node_info[i]))] for i in range(len(self.node_info))]
        order = []

        total_bookings = []
        for booking_id in booking_ids:
            cargo_state = self.cargo_state[booking_id]
            for cargo_info in cargo_state:
                node = cargo_info[0]
                unit = cargo_info[1]
                total_bookings.append((booking_id, node, unit, self.node_info[node[0]][node[1]][node[2]]['path']))
                unit_count[node[0]][node[1]][node[2]] += unit

        for rehandling_cargo in self.total_rehandling_cargo_list:
            parked_location = rehandling_cargo['parkedLocation'][0]
            deck, hold, node_number = int(parked_location[:-2]), int(parked_location[-2]), ord(parked_location[-1])-65
            node = (deck, hold, node_number)
            total_bookings.append((rehandling_cargo['BookingId'], node, rehandling_cargo['Unit'], self.node_info[node[0]][node[1]][node[2]]['path']))
            unit_count[node[0]][node[1]][node[2]] += rehandling_cargo['Unit']

        while True:
            remove_list = []
            for booking in total_bookings:
                temp = True
                for unload_path_node in booking[3]:
                    if unit_count[unload_path_node[0]][unload_path_node[1]][unload_path_node[2]] != 0:
                        temp = False
                        break
                if temp:
                    remove_list.append(booking)
            
            if len(remove_list) == 0:
                break

            for e in remove_list:
                node = e[1]
                unit = e[2]
                unit_count[node[0]][node[1]][node[2]] -= unit
                order.append(e)
                total_bookings.remove(e)

        if type == UNLOAD:
            return order
        else:
            return order[::-1]
        
    def set_result_order(self, result, type):
        """
        generate_result 함수에서 생성한 결과 dictionary의 "LoadingCargoData" 또는 "DischargingCargoData" 필드에
        선적 또는 하역 순서를 추가하는 함수

        Args:
            result (dict): 선적 및 하역 순서가 추가되지 않은 dictionary
            type (int): 작업 유형 (0은 하역, 1은 선적을 나타냄)  

        Return:
            result (dict): 선적 및 하역 순서가 추가된 결과 dictionary
        """
        if type == UNLOAD:
            for i, cargo in enumerate(self.unload_order):
                booking_id = cargo[0]
                node = cargo[1]
                unit_count = cargo[2]
    
                for j, data_node in enumerate(result['DischargingCargoData'][node[0]-1]['Nodes']):
                    if data_node['NodeId'] == str(node[0]) + str(node[1]) + chr(node[2]+65):
                        booking = self.bookings[booking_id]
                        path = self.node_info[node[0]][node[1]][node[2]]['path']
                        new_path = []
                        for e in path:
                            new_path.append(str(e[0]) + str(e[1]) + chr(e[2]+65))
                        new_path.append(data_node['NodeId'])

                        new_booking = {
                            "BookingId": booking.booking_id,
                            "UnitAEU": booking.unit_aeu,
                            "Unit": unit_count,
                            "POL": self.ports[booking.pol].port_id,
                            "POD": self.ports[booking.pod].port_id,
                            "Height": booking.height,
                            "UnitWeight": booking.unit_weight,
                            "CargoType": booking.cargo_type,
                            "path": new_path,
                            "pathDistance": self.node_info[node[0]][node[1]][node[2]]['distance'],
                            "parkedLocation": [],
                            "Length": booking.length,
                            "Width": booking.width,
                            "Shape": booking.shape,
                            "LoadSeq":'',
                            "DisSeq":i,
                            "FailedMessage":''
                        }
                        result['DischargingCargoData'][node[0]-1]['Nodes'][j]['Cargo'].append(new_booking)
                        break
        elif type == LOAD:
            for i, cargo in enumerate(self.load_order):
                booking_id = cargo[0]
                node = cargo[1]
                unit_count = cargo[2]
    
                for j, data_node in enumerate(result['LoadingCargoData'][node[0]-1]['Nodes']):
                    if data_node['NodeId'] == str(node[0]) + str(node[1]) + chr(node[2]+65):
                        booking = self.bookings[booking_id]
                        path = self.node_info[node[0]][node[1]][node[2]]['path']
                        new_path = []
                        for e in path:
                            new_path.append(str(e[0]) + str(e[1]) + chr(e[2]+65))
                        new_path.append(data_node['NodeId'])

                        new_booking = {
                            "BookingId": booking.booking_id,
                            "UnitAEU": booking.unit_aeu,
                            "Unit": unit_count,
                            "POL": self.ports[booking.pol].port_id,
                            "POD": self.ports[booking.pod].port_id,
                            "Height": booking.height,
                            "UnitWeight": booking.unit_weight,
                            "CargoType": booking.cargo_type,
                            "path": new_path,
                            "pathDistance": self.node_info[node[0]][node[1]][node[2]]['distance'],
                            "parkedLocation": [],
                            "Length": booking.length,
                            "Width": booking.width,
                            "Shape": booking.shape,
                            "LoadSeq":i,
                            "DisSeq":'',
                            "FailedMessage":''
                        }
                        result['LoadingCargoData'][node[0]-1]['Nodes'][j]['Cargo'].append(new_booking)
                        break

        return result
    
    def append_unload_order(self):
        """
        선적시 일어난 재취급 화물들을 {항 번호}_unload_test.json의 "DischargingCargoData" 필드에 추가하여 덮어쓰는 함수

        Args:
            None

        Returns:
            None
        """
        unload_result = json.load(open(self.cargoes_file_full_link, 'r'))
        max_seq = 0
        for deck in unload_result['DischargingCargoData']:
            for node in deck['Nodes']:
                for cargo in node['Cargo']:
                    if cargo['DisSeq'] > max_seq:
                        max_seq = cargo['DisSeq']
        
        for i, cargo in enumerate(self.unload_order):
            booking_id = cargo[0]
            node = cargo[1]
            unit_count = cargo[2]
            for j, data_node in enumerate(unload_result['DischargingCargoData'][node[0]-1]['Nodes']):
                if data_node['NodeId'] == str(node[0]) + str(node[1]) + chr(node[2]+65):
                    booking = self.bookings[booking_id]
                    path = self.node_info[node[0]][node[1]][node[2]]['path']
                    new_path = []
                    for e in path:
                        new_path.append(str(e[0]) + str(e[1]) + chr(e[2]+65))
                    new_path.append(data_node['NodeId'])

                    new_booking = {
                        "BookingId": booking.booking_id,
                        "UnitAEU": booking.unit_aeu,
                        "Unit": unit_count,
                        "POL": self.ports[booking.pol].port_id,
                        "POD": self.ports[booking.pod].port_id,
                        "Height": booking.height,
                        "UnitWeight": booking.unit_weight,
                        "CargoType": booking.cargo_type,
                        "path": new_path,
                        "pathDistance": self.node_info[node[0]][node[1]][node[2]]['distance'],
                        "parkedLocation": [],
                        "Length": booking.length,
                        "Width": booking.width,
                        "Shape": booking.shape,
                        "LoadSeq":'',
                        "DisSeq":i+max_seq+1,
                        "FailedMessage":''
                    }
                    unload_result['DischargingCargoData'][node[0]-1]['Nodes'][j]['Cargo'].append(new_booking)
                    break
    
        with open(self.cargoes_file_full_link, 'w', encoding='utf-8') as f:
            json.dump(unload_result, f, ensure_ascii=False, indent=2)

    
        

    def get_total_unavailable_aeu(self):
        """
        사용 불가능한 AEU를 계산하는 함수
        
        - Unavailable AEU = Dead Space + 높이가 0인 노드의 AEU 로 구성됨
        - Dead Space를 판단하는 기준
            - 특정 노드에 선적된 화물들의 Unit AEU중 가장 작은 Unit AEU보다 적은 공간이 남았을 경우 Dead Space로 간주

        Args:
            None

        Returns:
            float: Dead Space + Zero Height Node's Total AEU
        
        """
        dead_space_unavailable_aeu = 0
        zero_height_unavailable_aeu = 0
        for deck in range(1, self.deck_count+2):
            for block in self.block[deck]:
                for node in block:
                    node_aeu = self.node_info[node[0]][node[1]][node[2]]['NodeAEU']
                    node_height = self.node_info[node[0]][node[1]][node[2]]['HeightValue']
                    
                    if node_height < 0.1:
                        zero_height_unavailable_aeu += node_aeu
                        continue
                    
                    min_aeu_cargo = 10000000
                    for cargo in self.node_state_for_simulation[node[0]][node[1]][node[2]]:
                        booking_id = cargo[0]
                        unit_count = cargo[1]
                        booking = self.bookings[booking_id]
                        if booking.unit_aeu < min_aeu_cargo:
                            min_aeu_cargo = booking.unit_aeu
                        node_aeu -= booking.unit_aeu * unit_count
                    left_aeu = node_aeu

                    if left_aeu < min_aeu_cargo and min_aeu_cargo != 10000000:
                        dead_space_unavailable_aeu += left_aeu
                    
        # print("Unavailable AEU - Dead Space :", dead_space_unavailable_aeu)
        # print("Unavailable AEU - Zero Height :", zero_height_unavailable_aeu)
        return dead_space_unavailable_aeu + zero_height_unavailable_aeu
    
    def generate_result(self, port, score, rehandling_cargo, type):
        """
        각 항에서 선적 및 하역 결과를 JSON 형태로 변환 가능한 Dictionary 형태로 생성하는 함수
        
        - 각 항에서 선적 및 하역 작업 이후 각 화물에 대한 정보와 결과 점수를 Result Dictionary에 저장한다. 
        
        Args:
            port (int): 현재 작업 중인 포트의 인덱스
            score (dict): 선적/하역 작업의 점수 정보를 담은 딕셔너리
            rehandling_cargo (list): 재취급 화물 데이터를 담은 리스트
            type (int): 작업 유형 (0은 하역, 1은 선적을 나타냄)
            
        Returns:
            result: 생성된 결과 딕셔너리 (선하적 순서는 아직 담겨있지 않음)
        """
        result = {}
        port_info = self.ports[port]
        result['PortRotation'] = {"PortID":port_info.port_id, "PortSeq":port_info.port_seq, "PortName":port_info.port_name}
        result['Score'] = score
        load_cargo_data = []
        empty_cargo_data = []
        for deck in range(1, self.deck_count+1):
            data = {"Deck":-1, "Nodes":[]}
            empty_data = {"Deck":-1, "Nodes":[]}
            for hold in range(1, 5):
                for node in range(len(self.node_info[deck][hold])+10):
                    data['Deck'] = deck-1
                    empty_data['Deck'] = deck-1
                    node_info = self.node_info[deck][hold][node]
                    if node_info == {}:
                        continue

                    new_node = {}
                    new_node['NodeId'] = node_info['NodeId']
                    new_node['NodeType'] = node_info['NodeType']
                    new_node['NodeAEU'] = node_info['NodeAEU']
                    new_node['HeightType'] = node_info['HeightType']
                    new_node['HeightValue'] = node_info['HeightValue']
                    new_node['NodePosition'] = node_info['NodePosition']
                    new_node['Layout'] = node_info['Layout']
                    new_node['DeckNo'] = node_info['DeckNo']
                    new_node['HoldNo'] = node_info['HoldNo']
                    new_node['LeftAEU'] = node_info['NodeAEU']

                    empty_node = copy.deepcopy(new_node)
                    empty_node['Cargo'] = []
                    empty_data['Nodes'].append(empty_node)
                    
                    
                    cargo = []
                    for booking in self.node_state_for_simulation[deck][hold][node]:
                        new_node['LeftAEU'] -= self.bookings[booking[0]].unit_aeu * booking[1]
                        booking2 = self.bookings[booking[0]]
                        path = self.node_info[deck][hold][node]['path']
                        new_path = []
                        for e in path:
                            new_path.append(str(e[0]) + str(e[1]) + chr(e[2]+65))
                        new_path.append(new_node['NodeId'])
                        new_booking = {
                            "BookingId": booking2.booking_id,
                            "UnitAEU": booking2.unit_aeu,
                            "Unit": booking[1],
                            "POL": self.ports[booking2.pol].port_id,
                            "POD": self.ports[booking2.pod].port_id,
                            "Height": booking2.height,
                            "UnitWeight": booking2.unit_weight,
                            "CargoType": booking2.cargo_type,
                            "Length": booking2.length,
                            "Width": booking2.width,
                            "Shape": booking2.shape,
                            "path": new_path,
                            "pathDistance": self.node_info[deck][hold][node]['distance'],
                            "parkedLocation": []
                        }
                        
                        if len(new_booking['BookingId'].split('_')) > 1:
                            if type == LOAD and booking2.pol == port and 'cargoes' not in new_booking['BookingId'].split('_')[-1]: # 하역때 재취급이 일어나 새로운 Bookings로 등록되어 선적되는 화물, 하지만 Cargoes라면 여기서 반영되지 않아야 함
                                result['Score']['TotalRehandlingCount'] += new_booking['Unit']
                                result['Score']['TotalRehandlingDistance'] += new_booking['pathDistance'] * new_booking["Unit"]
                        
                        else:
                            if type == LOAD and booking2.pol == port:
                                result['Score']['loadNum'] += new_booking['Unit']
                        result['Score']['TotalLoadDistance'] += new_booking['pathDistance'] * new_booking["Unit"]

                        cargo.append(new_booking)
                    new_node['Cargo'] = cargo
                    data['Nodes'].append(new_node)

                    result['Score']['TotalUsingAEU'] += new_node['NodeAEU'] - new_node['LeftAEU']

            load_cargo_data.append(data)
            empty_cargo_data.append(empty_data)

        result['Score']['TotalUnavailableAEU'] = self.get_total_unavailable_aeu()
        result['Score']['TotalLeftAEU'] = self.total_storage - result['Score']['TotalUsingAEU'] - result['Score']['TotalUnavailableAEU']
        
        result['LoadCargoData'] = load_cargo_data
        result['RehandlingCargoData'] = rehandling_cargo

        if type == UNLOAD:
            result['FailCargoData'] = []
            result["LoadingCargoData"] = []
            result["DischargingCargoData"] = empty_cargo_data
        elif type == LOAD:
            result['FailCargoData'] = []
            for fail_booking in self.fail_cargo_data[port_info.port_seq]:
                fail_booking = {
                    "BookingId": fail_booking.booking_id,
                    "UnitAEU": fail_booking.unit_aeu,
                    "Unit": fail_booking.unit,
                    "POL": self.ports[fail_booking.pol].port_id,
                    "POD": self.ports[fail_booking.pod].port_id,
                    "Height": fail_booking.height,
                    "UnitWeight": fail_booking.unit_weight,
                    "CargoType": fail_booking.height_type,
                    "Length": fail_booking.length,
                    "Width": fail_booking.width,
                    "Shape": fail_booking.shape,
                    "path": []
                }
                result['FailCargoData'].append(fail_booking)
            result["LoadingCargoData"] = empty_cargo_data
            result["DischargingCargoData"] = []
        
        result["Blocks"] = []
        for deck in range(1, self.deck_count+1):
            for i, block in enumerate(self.block[deck]):
                block_info = {
                    "DeckNo":deck,
                    "BlockName":str(deck) + '-' + str(i),
                    "Nodes" : [],
                    "AEU" : self.blocks_capacity[deck][i]
                }
                for node in block:
                    node_info = self.node_info[node[0]][node[1]][node[2]]
                    new_node = {}
                    new_node['NodeId'] = node_info['NodeId']
                    new_node['NodeType'] = node_info['NodeType']
                    new_node['NodeAEU'] = node_info['NodeAEU']
                    new_node['HeightType'] = node_info['HeightType']
                    new_node['HeightValue'] = node_info['HeightValue']
                    new_node['NodePosition'] = node_info['NodePosition']
                    new_node['Layout'] = node_info['Layout']
                    new_node['DeckNo'] = node_info['DeckNo']
                    new_node['HoldNo'] = node_info['HoldNo']
                    block_info["Nodes"].append(new_node)
                result['Blocks'].append(block_info)


        # if type == UNLOAD:
        #     with open(self.output_directory + '/' + '{}_unload_test.json'.format(port_info.port_seq), 'w', encoding='utf-8') as f:
        #         json.dump(result, f, ensure_ascii=False, indent=2)
        # elif type == LOAD:
        #     with open(self.output_directory + '/' + '{}_load_test.json'.format(port_info.port_seq), 'w', encoding='utf-8') as f:
        #         json.dump(result, f, ensure_ascii=False, indent=2)
        return result
    
    # 선적이나 하역시에 재취급 발생 여부를 확인. 단순히 지정된 path에 가로막는 화물이 있는지 확인하면 됨.
    def check_rehandling(self, node, port, type):
        """
        재취급 여부를 확인하는 함수
        
        - 특정 노드에서 선적 또는 하역 과정 중 경로상의 다른 노드들과의 충돌 여부를 확인한다. 
        - 충돌이 발생하는 경우 재취급 여부를 판단한 뒤 재취급 노드들을 리스트 형태로 반환한다.

        처리 흐름:
            - `node_info`에서 입력 노드에 해당하는 경로(`node_info[deck][hold][node_number]['path']`)를 가져와 경로상의 노드들을 확인한다.
            - 각 경로 노드에 있는 화물 예약(`bookings`)과 해당 노드의 최대 용량(`capacity`)을 확인한다.
            - 만약 특정 예약 화물이 현재 포트가 아닌 다른 포트를 목적지로 가질 경우, 해당 노드의 용량을 감소시킨다.
            - 용량이 제한 비율(`node_pass_by_rate`) 아래로 감소하면 해당 노드는 재취급이 필요하다고 판단되어 `blocking_nodes` 에 추가된다.
        

        Args:
            node (tuple): 확인할 노드의 위치 정보 (덱 번호, 홀 번호, 노드 번호)
            port (int): 현재 작업 중인 포트의 인덱스
            type (int): 작업 유형 (0은 선적, 1은 하역을 나타냄)
            
        Returns:
            tuple:
                - bool: 재취급 여부 (충돌이 발생하면 True, 그렇지 않으면 False)
                - list: 충돌이 발생한 노드들의 리스트
        """
        blocking_nodes = []
        path_to_node = self.node_info[node[0]][node[1]][node[2]]['path']
        for path_node in path_to_node:
            bookings = self.node_state_for_simulation[path_node[0]][path_node[1]][path_node[2]]
            capacity = self.node_info[path_node[0]][path_node[1]][path_node[2]]['NodeAEU']
            for booking in bookings:
                path_booking_id = booking[0]
                path_booking = self.bookings[path_booking_id]

                if type == UNLOAD:
                    path_booking_port = path_booking.pol
                elif type == LOAD:
                    path_booking_port = path_booking.pod

                if path_booking_port != port:
                    capacity -= path_booking.unit_aeu * booking[1]
                    if capacity < self.node_info[path_node[0]][path_node[1]][path_node[2]]['NodeAEU'] * ((100-self.node_pass_by_rate)/100):
                        blocking_nodes.append(path_node)
                        # print(path_node, path_node in self.is_path_node, path_booking.pol, path_booking.pod, path_booking.height_type, '와 충돌하였음')
                        
        if len(blocking_nodes) > 0:
            return True, blocking_nodes
        return False, blocking_nodes

    def unload_simulation(self, pod):
        """
        하역 시뮬레이션을 수행하는 함수
        
        - `pod` 가 시뮬레이션의 동작 항 번호에 해당하는 예약 화물들을 하역한다.
        -  하역 과정에서 발생하는 재취급(rehandling) 화물을 추적하여 거리, AEU 사용, 총 하역 거리 등을 업데이트한다. 
        - 이후 결과는 JSON으로 저장된다.
    
        내부 함수:
            - `unload_one_booking(booking, cargo_state)`: 특정 화물을 하역하며, 그 과정에 재취급이 필요한 지 판단하는 함수
            - Args:
                - booking (Booking): 하역할 화물 예약 객체
                - cargo_state (list): 해당 화물의 상태를 나타내는 리스트
            - Returns:
                - int: 하역 거리를 반환
                
        Args:
            pod (int): 현재 하역이 진행되는 항
        
        Returns:
            list: 하역 처리된 화물 예약 Booking Id 리스트
        """
        bookings_unload = []
        for pol in range(len(self.ports)):
            for height_type in range(len(self.height_type_boundary)):
                bookings_unload.extend(self.cargo_ids[pol][pod][height_type])
        score = {
            "loadNum": 0,
            "TotalUsingAEU": 0,
            "TotalLeftAEU": 0,
            "TotalUnavailableAEU": 0.0,
            "TotalLoadDistance": 0,
            "TotalUnloadDistance": 0,
            "TotalRehandlingDistance": 0,
            "TotalRehandlingCount": 0
        }
        rehandling_cargo = []
        remove_list = []
        rehandling_visited = defaultdict(int)
        def unload_one_booking(booking, cargo_state):
            unload_distance = 0
            for cargo_info in cargo_state:
                node = cargo_info[0]
                rehandling, blocking_nodes = self.check_rehandling(node, pod, 1)
                if rehandling:
                    # 재취급이 일어난다면 일단 모두 하역하고 나중에 다시 실어야 함
                    for blocking_node in blocking_nodes:
                        if rehandling_visited[str(blocking_node)] == 0:
                            rehandling_visited[str(blocking_node)] = 1
                            for cargo in self.node_state_for_simulation[blocking_node[0]][blocking_node[1]][blocking_node[2]]:
                                booking_id = cargo[0]
                                unit_count = cargo[1]
                                booking2 = self.bookings[booking_id]
                                if booking2.pod > pod:
                                    new_booking = {
                                        "BookingId": booking2.booking_id,
                                        "UnitAEU": booking2.unit_aeu,
                                        "Unit": unit_count,
                                        "POL": self.ports[booking2.pol].port_id,
                                        "POD": self.ports[booking2.pod].port_id,
                                        "Height": booking2.height,
                                        "UnitWeight": booking2.unit_weight,
                                        "CargoType": booking2.cargo_type,
                                        "Length": booking2.length,
                                        "Width": booking2.width,
                                        "Shape": booking2.shape,
                                        "path": [],
                                        "pathDistance": 0,
                                        "parkedLocation": [str(blocking_node[0]) + str(blocking_node[1]) + chr(blocking_node[2]+65)]
                                    }
                                    score['TotalRehandlingCount'] += unit_count
                                    score['TotalRehandlingDistance'] += self.node_info[blocking_node[0]][blocking_node[1]][blocking_node[2]]['distance'] * unit_count
                                    score["TotalUnloadDistance"] += self.node_info[blocking_node[0]][blocking_node[1]][blocking_node[2]]['distance'] * unit_count

                                    rehandling_cargo.append(new_booking)
                                    remove_list.append((blocking_node, booking_id, unit_count))
                                    self.total_rehandling_cargo_dict[str(blocking_node)].append((booking_id, unit_count))
                                    
                unit = cargo_info[1]
                self.node_state_for_simulation[node[0]][node[1]][node[2]].remove((booking.booking_id, unit))
                unload_distance += self.node_info[node[0]][node[1]][node[2]]['distance']*unit
            
            return unload_distance
                    
        for booking_id in bookings_unload:
            unload_distance = unload_one_booking(self.bookings[booking_id], self.cargo_state[booking_id])
            score["TotalUnloadDistance"] += unload_distance
            

        for remove_item in remove_list:
            blocking_node = remove_item[0]
            self.node_state_for_simulation[blocking_node[0]][blocking_node[1]][blocking_node[2]] = []

        self.total_rehandling_cargo_list = rehandling_cargo
        unload_result = self.generate_result(pod, score, self.total_rehandling_cargo_list, 0)
        return bookings_unload, unload_result
    

    def load_simulation(self, pol):
        """
        선적 시뮬레이션을 수행하는 함수
        
        - `pol` 이 시뮬레이션의 동작 항 번호에 해당하는 예약 화물들을 선적한다.
        - 선적 과정에서 발생하는 재취급(rehandling) 화물을 추적하여 거리, AEU 사용, 총 선적 거리 등을 업데이트한다. 
        - 이후 결과는 JSON으로 저장된다.
    
        내부 함수:
            - `load_one_booking(booking, cargo_state)`: 특정 화물을 선적하며, 그 과정에 재취급이 필요한 지 판단하는 함수
            - Args:
                - booking (Booking): 선적할 화물 예약 객체
                - cargo_state (list): 해당 화물의 상태를 나타내는 리스트
            - Returns:
                - int: 선적 거리를 반환
                
        Args:
            pod (int): 현재 선적이 진행되는 항
        
        Returns:
            list: 선적 처리된 화물 예약 Booking Id 리스트
        """
        bookings_load = []
        for pod in range(len(self.ports)):
            for height_type in range(len(self.height_type_boundary)):
                bookings_load.extend(self.cargo_ids[pol][pod][height_type])

        score = {
            "loadNum": 0,
            "TotalUsingAEU": 0,
            "TotalLeftAEU": 0,
            "TotalUnavailableAEU": 0.0,
            "TotalLoadDistance": 0,
            "TotalUnloadDistance": 0,
            "TotalRehandlingDistance": 0,
            "TotalRehandlingCount": 0
        }
        rehandling_cargo = []
        remove_list = []
        append_list = []
        rehandling_visited = defaultdict(int)

        def load_one_booking(booking, cargo_state):
            for cargo_info in cargo_state:
                node = cargo_info[0]
                rehandling, blocking_nodes = self.check_rehandling(node, pol, 0)
                if rehandling:
                    for blocking_node in blocking_nodes:
                        if rehandling_visited[str(blocking_node)] == 0:
                            rehandling_visited[str(blocking_node)] = 1

                            # 선적 때 생긴 재취급은 내리는 거리와 다시 싣는 거리를 둘 다 고려
                            for cargo in self.node_state_for_simulation[blocking_node[0]][blocking_node[1]][blocking_node[2]]:
                                booking_id = cargo[0]
                                unit_count = cargo[1]
                                booking2 = self.bookings[booking_id]
                                if booking2.pol < pol:
                                    new_booking = {
                                        "BookingId": booking2.booking_id,
                                        "UnitAEU": booking2.unit_aeu,
                                        "Unit": unit_count,
                                        "POL": self.ports[booking2.pol].port_id,
                                        "POD": self.ports[booking2.pod].port_id,
                                        "Height": booking2.height,
                                        "UnitWeight": booking2.unit_weight,
                                        "CargoType": booking2.cargo_type,
                                        "Length": booking2.length,
                                        "Width": booking2.width,
                                        "Shape": booking2.shape,
                                        "path": [],
                                        "pathDistance": 0,
                                        "parkedLocation": [str(blocking_node[0]) + str(blocking_node[1]) + chr(blocking_node[2]+65)]
                                    }
                                    score['TotalRehandlingDistance'] += self.node_info[blocking_node[0]][blocking_node[1]][blocking_node[2]]['distance'] * unit_count
                                    rehandling_cargo.append(new_booking)
                                    remove_list.append((blocking_node, booking_id, unit_count))
                                    self.total_rehandling_cargo_dict[str(blocking_node)].append((booking_id, unit_count))
                                
                unit = cargo_info[1]
                append_list.append((node, booking.booking_id, unit))

        # 화물을 선적하는 단계
        for booking_id in bookings_load:
            load_one_booking(self.bookings[booking_id], self.cargo_state[booking_id])

        for remove_item in remove_list:
            blocking_node = remove_item[0]
            self.node_state_for_simulation[blocking_node[0]][blocking_node[1]][blocking_node[2]] = []
        
        for append_item in append_list:
            node = append_item[0]
            booking_id = append_item[1]
            unit = append_item[2]
            self.node_state_for_simulation[node[0]][node[1]][node[2]].append((booking_id, unit))

        rehandling_aeu = 0
        for k, v in self.total_rehandling_cargo_dict.items():
            deck, hold, node = int(k.split(',')[0].lstrip('(')), int(k.split(',')[1].lstrip(' ')), int(k.split(',')[2].lstrip(' ').rstrip(')'))
            for booking in v:
                self.node_state_for_simulation[deck][hold][node].append(booking)
                score['TotalRehandlingDistance'] += self.node_info[deck][hold][node]['distance']*booking[1]
                score['TotalRehandlingCount'] += booking[1]
                rehandling_aeu += booking[1] * self.bookings[booking[0]].unit_aeu
        self.total_rehandling_cargo_list.extend(rehandling_cargo)
        
        load_result = self.generate_result(pol, score, self.total_rehandling_cargo_list, 1)

        # 선적 후 데크의 홀드별로 하중을 계산
        # 일단은, 보류
        # for deck in range(1, self.deck_count+1):
        #     for hold in range(1, self.hold_count+1):
        #         print(deck, hold)
        #         total_weight = 0
        #         for node in range(len(self.node_state_for_simulation[deck][hold])):
        #             # print(deck, hold, node, self.node_state_for_simulation[deck][hold][node])
        #             for booking in self.node_state_for_simulation[deck][hold][node]:
        #                 booking_id = booking[0]
        #                 unit_count = booking[1]
        #                 total_weight += self.bookings[booking_id].unit_weight*unit_count
        #         print('weight :', total_weight)
        #     print()
        return bookings_load, load_result
    
    # ========== Simulation Part - End ========== #
    ###############################################
    
    def main(self):
        self.get_input()
     
        self.set_left_container_aeu()
        self.show_capacity() # 디버깅용 함수. 이 함수를 통해 총 여유 공간과 선적해야 할 화물의 양을 확인할 수 있음

        self.set_priorities()
        heap = self.set_heap()
        self.start_time = time.time()

        result = self.make_load_plan(heap) 
        if result == False:
            self.finalize_planning()

        self.add_existing_cargoes()

        rehandling_port_seq, rehandling_bookings = self.simulation()

        remaining_port_ids = [self.ports[i].port_id for i in range(1, len(self.ports)) if self.ports[i].port_seq >= rehandling_port_seq]
        return rehandling_port_seq, remaining_port_ids, rehandling_bookings, self.backtrack_times
    
def main(input_directory, input_file, cargoes_file_directory):
    """
    재취급시 재배치 기능을 적용하여 한 항에서 선적 계획을 생성하는 함수

    Args:
        input_directory (str): 입력 파일들이 존재하는 폴더의 경로
        input_file (str): 선적 계획을 생성할 입력 파일의 이름
        cargoes_file_directory (str): 이전 항까지의 출력 결과가 저장된 폴더의 경로
    
    Returns:
        None
    """
    # 입력 데이터 #
    total_backtrack_times = 0
    input_directory = input_directory
    input_file = input_file
    port_number= input_file.split('.json')[0].split('PORT')[-1]

    origin_input_file = input_file
    origin_input_file_full_link = '/'.join([program_directory, input_directory, input_file])
    input_file_full_link = '/'.join([program_directory, input_directory, input_file])
    print(input_file_full_link)

    port_sub_booking_data_directory = 'PORT' + port_number + '_Sub Booking Data'
    os.makedirs('/'.join([program_directory, input_directory, port_sub_booking_data_directory]), exist_ok=True)

    origin_data = json.load(open(origin_input_file_full_link, 'r'))
    origin_booking_pol = {booking["BookingId"]: booking["POL"] for booking in origin_data["Bookings"]}

    # 2번째 포트 이후에서 동작한다면 이전 항에서의 선적 상태가 필요함
    cargoes_file_directory = cargoes_file_directory
    cargoes_file = port_number + '_unload_test.json'
    cargoes_file_full_link = '/'.join([program_directory, cargoes_file_directory, cargoes_file])

    # 이 while문은 재취급시 재배치를 위해 존재
    # 만약 하역시 재취급이 발생했다면, 재취급 화물을 새로운 화물로 취급하여 새로운 Booking Data를 생성함
    while True:
        planner = Planner(input_file_full_link, cargoes_file_full_link)
        rehandling_port_seq, remaining_port_ids, rehandling_bookings, backtrack_times = planner.main()
        total_backtrack_times += backtrack_times
        print(rehandling_port_seq, remaining_port_ids)
        if len(remaining_port_ids) == 0: # 모든 항까지 선적이 끝났다면
            break
        
        filtered_bookings = [booking for booking in origin_data["Bookings"] if booking["POL"] in remaining_port_ids]   
        unduplicated_bookings = defaultdict(int)
        for booking in rehandling_bookings:
            booking_id = booking['BookingId']
            if unduplicated_bookings[booking_id] == 0:
                unduplicated_bookings[booking_id] = {
                    'BookingId': booking['BookingId'] + '_' + str(rehandling_port_seq),
                    'UnitAEU': booking['UnitAEU'],
                    'Unit': booking['Unit'],
                    'POL': remaining_port_ids[0],
                    'POD': booking['POD'],
                    'Height': booking['Height'],
                    'UnitWeight': booking['UnitWeight'],
                    'CargoType': booking['CargoType'],
                    'Length': booking['Length'],
                    'Width': booking['Width'],
                    'Shape': booking['Shape']
                }
            else:
                unduplicated_bookings[booking_id]['Unit'] += booking['Unit']

        for booking_id, booking in unduplicated_bookings.items():
            filtered_bookings.append(booking)
        
        # 새로운 JSON 구조 생성
        new_data = origin_data.copy()  # 원래 데이터 복사
        new_data["Bookings"] = filtered_bookings  # 필터링된 Bookings로 교체
        
 
        # 새로운 JSON 파일로 저장
        input_file = origin_input_file.split('.json')[0] + '_PORT' + str(rehandling_port_seq) + '.json'
        input_file_full_link = '/'.join([program_directory, input_directory, port_sub_booking_data_directory, input_file])
        with open(input_file_full_link, 'w') as file:
            json.dump(new_data, file, indent=4)

        port_number= input_file.split('.json')[0].split('PORT')[-1]
        cargoes_file = port_number + '_unload_test.json'
        cargoes_file_full_link = '/'.join([program_directory, cargoes_file_directory, cargoes_file])

    # 마지막으로, 재취급시 재배치 기능을 위해 변경했던 요소들을 원래대로 변경
    output_directory = program_directory + '/' + origin_data['InputParam']['ResultFolder']
    for file_name in os.listdir(output_directory):
        if file_name.endswith('.json'):
            file_path = os.path.join(output_directory, file_name)
            
            # 파일 읽기
            with open(file_path, 'r') as file:
                data = json.load(file)
                
                # "LoadCargoData" -> "Nodes" -> "Cargo"에 접근

                modified = False  # 파일 수정 여부 체크

                for data_name in ['LoadCargoData', 'LoadingCargoData', 'DischargingCargoData']:
                    decks = data[data_name]
                    for deck in decks:
                        nodes = deck['Nodes']

                        for node in nodes:
                            cargos = node['Cargo']
                            
                            for cargo in cargos:
                                booking_id = cargo.get("BookingId", "")
                                
                                if '_' in booking_id:
                                    modified = True # 파일이 수정되었음을 표시
                                    # BookingId를 split하고 첫 번째 요소로 변경
                                    split_booking_id = booking_id.split("_")[0]
                                    
                                    # POL을 origin_booking_pol에서 가져와 설정
                                    if split_booking_id in origin_booking_pol:
                                        cargo["BookingId"] = split_booking_id
                                        cargo["POL"] = origin_booking_pol[split_booking_id]
                                    else:
                                        cargo["BookingId"] = split_booking_id

                # 파일이 수정된 경우, 변경 내용을 덮어쓰기
                if modified:
                    with open(file_path, 'w') as file:
                        json.dump(data, file, indent=2)
    return total_backtrack_times
            
if __name__ == "__main__":


    input_directory = 'RSSP In,Out Data Example'
    input_file = 'InputData_v3_20231207_PORT1.json'

    cargoes_file_directory = 'results\\diff_load_rates_optimization\\load_rate30_0_PORT1.json'
    main(input_directory, input_file, cargoes_file_directory)
    