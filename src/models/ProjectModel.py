from .BaseDataModel import BaseDataModel
from .db_schemes import Project
from .enums.DataBaseEnum import DataBaseEnum


class ProjectModel(BaseDataModel):

    def __init__(self, db_client):
        super().__init__(db_client = db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        indexes = Project.get_indexes()
        for index in indexes:
            await self.collection.create_index(
                index["key"],
                name=index["name"],
                unique=index["unique"]
            )

    async def create_project(self,project : Project ):
        result = await self.collection.insert_one(
        project.model_dump(by_alias=True, exclude_none=True)
    )
        project.id = result.inserted_id
        return project.id

    async def get_project_or_create_one(self, project_id: str):

        record = await self.collection.find_one({
            "project_id": project_id
        })

        if record is None:
            # create new project
            project = Project(_id=None, project_id=project_id)
            await self.create_project(project=project)

            return project
        
        return Project(**record)

    async def get_all_projects(self, page : int = 1 , page_size : int = 5):
        total_count = await self.collection.count_documents({})
        total_pages = total_count  // page_size
        if total_count % page_size > 0:
            total_pages += 1

        cursor = self.collection.find().skip((page - 1) * page_size).limit(page_size)
        projects = []
        async for record in cursor:
            projects.append(Project(**record))
        return {
            "total_count": total_count,
            "total_pages": total_pages,
            "current_page": page,
            "projects": projects
        }   
