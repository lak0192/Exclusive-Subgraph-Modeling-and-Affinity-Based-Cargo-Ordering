class Port:
    """
    각 항의 클래스
    """
    def __init__(self, port_id, port_seq, port_name):
        self.port_id = port_id
        self.port_seq = port_seq
        self.port_name = port_name
        
    def __repr__(self):
        return 'Port Id : {}, Port Seq : {}, Port Name : {}'.format(self.port_id, self.port_seq, self.port_name) 
    

class Booking:
    """
    Booking Id별 예약 화물 클래스 
    """
    def __init__(self, booking_id, unit_aeu, unit, pol, pod, height, unit_weight, cargo_type, length, width, shape, height_type):
        self.booking_id = booking_id
        self.unit_aeu = unit_aeu
        self.unit = unit
        self.pol = pol
        self.pod = pod
        self.height = height
        self.unit_weight = unit_weight
        self.cargo_type = cargo_type
        self.length = length
        self.width = width
        self.shape = shape
        self.height_type = height_type


    def __repr__(self):
        return 'POLPOD : {}, height : {}'.format((self.pol, self.pod), self.height)

class Deck:
    """
    각 데크의 클래스
    """
    def __init__(self, deck_number, permitted_cargo_type, deck_cog, nodes, links, height_steps, lifatable_links, ramp_links):
        self.deck_number = deck_number # 데크넘버
        self.permitted_cargo_type = permitted_cargo_type
        self.deck_cog = deck_cog
        self.nodes = nodes
        self.links = links
        self.height_steps = height_steps
        self.liftable_links = lifatable_links
        self.links.extend(ramp_links)
