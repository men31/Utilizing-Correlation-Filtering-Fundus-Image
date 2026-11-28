

def create_bbox(center:tuple, shape:tuple) -> tuple:
    '''
    Arguments:
        - center [tuple]: tuple of bbox's center (center_x, center_y)
        - shape [tuple]: tuple of bbox's shape (width, height)
    
    Returns:
        - bbox [tuple]: the bounding box (top_left, bottom_right)
    '''
    half_width, half_height = shape[0] // 2, shape[1] // 2 
    bbox = ((int(center[0] - half_width), int(center[1] - half_height)), (int(center[0] + half_width), int(center[1] + half_height)))
    return bbox